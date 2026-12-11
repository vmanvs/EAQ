"""Perturbations for LIBERO rollouts (milestone M2): actuator lag and camera noise.

Runs inside the LIBERO client (Python 3.8, robosuite 1.4.1, LIBERO f78abd6). install() patches
robosuite or LIBERO classes in the current process before openpi's main.py runs, so main.py stays
unmodified. A severity of zero installs nothing: that bypass leaves the code path identical to a
nominal run, which a filter run with alpha = 1 would not guarantee (s + 1.0 * (c - s) need not
round back to c).

Actuator lag
    LIBERO drives the Panda with robosuite's OSC_POSE controller. Each 20 Hz policy step sets an
    end-effector goal (current pose plus the scaled delta), and the controller then recomputes
    joint torques at every 2 ms physics substep, 25 times per policy step. The lag is a first-order
    response on those joint torques, after robosuite's torque-limit clipping:

        u_applied[k] = u_applied[k-1] + alpha * (u_commanded[k] - u_applied[k-1])
        alpha = 1 - exp(-physics_dt / tau)

    It acts inside the OSC feedback loop, as a motor's torque response would, rather than on the
    policy's normalized deltas (which are relative to the pose at each policy step, so filtering
    them is not a lag of any physical signal). The filter starts at the first commanded torque of
    each episode (no start-up transient); robosuite builds a new controller on every reset, and
    the filter state lives on the controller. The first commands of an episode are main.py's
    settling steps (dummy actions), so the filter has settled before the policy acts. The gripper
    is not lagged: robosuite's Panda gripper is already rate-limited (its position target moves
    0.01 of its range per substep). A torque filter approximates actuator lag; it is not a motor
    model.

Camera noise
    Additive Gaussian noise on both camera images as the environment returns them (uint8,
    256 x 256, before main.py's flip, resize to 224 and padding): x -> round(clip(x/255 + N(0,
    std), 0, 1) * 255). Noise is independent per pixel, channel, camera and frame (no temporal
    correlation). It comes from its own generator, seeded per episode from (noise seed, task's
    BDDL file name, episode index), so it never draws from numpy's global random state, which
    LIBERO's later trials depend on. Two models therefore see the same noise at the same step of
    the same episode, for as long as their trajectories have not diverged in length.
"""

import math
import zlib

import numpy as np

CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")


class FirstOrderLag:
    """u[k] = u[k-1] + alpha * (c[k] - u[k-1]); the first call returns c unchanged."""

    def __init__(self, tau_s, dt):
        if tau_s <= 0 or dt <= 0:
            raise ValueError("tau and dt must be positive (tau = 0 is the bypass: do not filter)")
        self.tau_s = tau_s
        self.dt = dt
        self.alpha = 1.0 - math.exp(-dt / tau_s)
        self.state = None

    def __call__(self, commanded):
        commanded = np.asarray(commanded, dtype=np.float64)
        if self.state is None:
            self.state = commanded.copy()
        else:
            self.state = self.state + self.alpha * (commanded - self.state)
        return self.state.copy()


def install_actuator_lag(tau_ms):
    """Lag the OSC controller's joint torques by a first-order response with time constant tau_ms."""
    if tau_ms <= 0:
        return None
    from robosuite.controllers.osc import OperationalSpaceController

    original = OperationalSpaceController.run_controller
    if getattr(original, "_eaq_lag", False):
        raise RuntimeError("actuator lag is already installed")
    tau_s = tau_ms / 1000.0

    def run_controller(self):
        torques = self.clip_torques(original(self))  # the same limits SingleArm.control clips to
        lag = self.__dict__.get("_eaq_torque_lag")
        if lag is None:
            lag = self._eaq_torque_lag = FirstOrderLag(tau_s, float(self.sim.model.opt.timestep))
        return lag(torques)

    run_controller._eaq_lag = True
    OperationalSpaceController.run_controller = run_controller
    return {"tau_ms": tau_ms, "signal": "OSC joint torques after clipping, each physics substep",
            "gripper": "not lagged", "initialization": "first commanded torque of each episode"}


def episode_noise_seed(seed, bddl_name, episode):
    return np.random.SeedSequence([seed, zlib.crc32(bddl_name.encode("utf-8")), episode])


def add_image_noise(image, std, generator):
    noisy = image.astype(np.float64) / 255.0 + generator.normal(0.0, std, size=image.shape)
    return np.round(np.clip(noisy, 0.0, 1.0) * 255.0).astype(np.uint8)


def install_camera_noise(std, seed):
    """Add Gaussian noise (std in units of the full 0-1 intensity range) to both camera images."""
    if std <= 0:
        return None
    from libero.libero.envs.env_wrapper import ControlEnv

    if getattr(ControlEnv.step, "_eaq_noise", False):
        raise RuntimeError("camera noise is already installed")
    original_init, original_reset = ControlEnv.__init__, ControlEnv.reset
    original_step, original_set_init_state = ControlEnv.step, ControlEnv.set_init_state

    def corrupt(self, obs):
        for key in CAMERA_KEYS:
            if key in obs:
                obs[key] = add_image_noise(obs[key], std, self._eaq_noise_rng)
        return obs

    def __init__(self, bddl_file_name, *args, **kwargs):
        original_init(self, bddl_file_name, *args, **kwargs)
        self._eaq_bddl_name = str(bddl_file_name).replace("\\", "/").rsplit("/", 1)[-1]
        self._eaq_episode = -1
        self._eaq_noise_rng = None

    def reset(self):
        self._eaq_episode += 1
        self._eaq_noise_rng = np.random.Generator(np.random.PCG64(
            episode_noise_seed(seed, self._eaq_bddl_name, self._eaq_episode)))
        return corrupt(self, original_reset(self))

    def step(self, action):
        obs, reward, done, info = original_step(self, action)
        return corrupt(self, obs), reward, done, info

    def set_init_state(self, init_state):
        return corrupt(self, original_set_init_state(self, init_state))

    step._eaq_noise = True
    ControlEnv.__init__, ControlEnv.reset = __init__, reset
    ControlEnv.step, ControlEnv.set_init_state = step, set_init_state
    return {"std": std, "seed": seed, "cameras": list(CAMERA_KEYS),
            "injection": "uint8 env images, before main.py's flip, resize and padding",
            "temporal_correlation": "none", "clipping": "[0, 1], then rounded to uint8"}


def install(lag_ms=0.0, noise_std=0.0, noise_seed=0):
    """Install the non-zero perturbations; returns what was installed, for the run's report."""
    return {"actuator_lag": install_actuator_lag(lag_ms),
            "camera_noise": install_camera_noise(noise_std, noise_seed)}
