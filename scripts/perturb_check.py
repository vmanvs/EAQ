"""Check eaq_perturb.py in the LIBERO client, without a policy, GPU or renderer (milestone M2).

Replays one fixed program of actions (settle, move up, move forward, turn, close the gripper) from
a LIBERO initial state, once per condition, each in a fresh process because the patches are
class-level. Checks:

1. Nominal twice: identical simulator states, so MuJoCo is deterministic here and any difference
   below comes from the perturbation.
2. Bypass (all severities zero): robosuite and LIBERO classes untouched, states identical to nominal.
3. Camera noise alone: states and numpy's global random state identical to nominal (noise must not
   touch physics or LIBERO's random stream); images change, and two runs give the same noise.
4. Lag: the filter follows u[k] = u[k-1] + alpha * (c[k] - u[k-1]) exactly, starts at the first
   command, and its output is what reaches sim.data.ctrl.
5. Lag severities: how far and how late the end effector follows the nominal path, in mm and ms.

Usage (client venv, LIBERO_CONFIG_PATH and PYTHONPATH set as libero_rollout.py sets them):
    python perturb_check.py --out check.json [--lags 5 10 20 40] [--noise 0.02]
Camera checks need a renderer (MUJOCO_GL=egl or osmesa); without one, pass --noise 0 to skip them.
"""

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

SETTLE = [[0.0] * 6 + [-1.0]] * 10  # main.py's num_steps_wait with LIBERO_DUMMY_ACTION
PROGRAM = (SETTLE
           + [[0, 0, 0.3, 0, 0, 0, -1.0]] * 12 + [[0.0] * 6 + [-1.0]] * 8   # up, then hold
           + [[0.3, 0, 0, 0, 0, 0, -1.0]] * 12 + [[0.0] * 6 + [-1.0]] * 8   # forward, then hold
           + [[0, 0, 0, 0, 0, 0.3, -1.0]] * 12 + [[0.0] * 6 + [-1.0]] * 8   # turn, then hold
           + [[0.0] * 6 + [1.0]] * 12 + [[0.0] * 6 + [1.0]] * 8)            # close the gripper
UP = (len(SETTLE), len(SETTLE) + 20)  # policy steps of the "up" segment and its hold


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def child(config):
    """One condition: replay PROGRAM and print the trajectory as JSON."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import eaq_perturb
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.controllers.osc import OperationalSpaceController

    before = {name: getattr(cls, name) for cls, names in ((OperationalSpaceController, ["run_controller"]),
              (ControlEnv, ["__init__", "reset", "step", "set_init_state"])) for name in names}
    installed = eaq_perturb.install(config["lag_ms"], config["noise_std"], config["noise_seed"])
    after = {name: getattr(cls, name) for cls, names in ((OperationalSpaceController, ["run_controller"]),
             (ControlEnv, ["__init__", "reset", "step", "set_init_state"])) for name in names}
    untouched = all(before[name] is after[name] for name in before)

    # Record every lag-filter call (commanded in, applied out), to check the recursion exactly.
    filter_calls = []
    lag_call = eaq_perturb.FirstOrderLag.__call__

    def recording_call(self, commanded):
        out = lag_call(self, commanded)
        filter_calls.append((id(self), self.alpha, np.array(commanded, dtype=np.float64), out.copy()))
        return out

    eaq_perturb.FirstOrderLag.__call__ = recording_call

    # Record the end-effector position and output torques at every physics substep (reads only).
    substeps = []
    run = OperationalSpaceController.run_controller

    def recording_run(self):
        torques = run(self)
        substeps.append((np.array(self.ee_pos), np.array(torques)))
        return torques

    OperationalSpaceController.run_controller = recording_run

    suite = benchmark.get_benchmark_dict()[config["suite"]]()
    task = suite.get_task(config["task"])
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    render = config["noise_std"] > 0 or config["render"]
    env = ControlEnv(bddl_file_name=str(bddl), has_offscreen_renderer=render, use_camera_obs=render,
                     camera_heights=256, camera_widths=256)
    env.seed(7)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(config["task"])[config["trial"]])
    robot = env.env.robots[0]
    steps, ctrl_ok, started = [], True, time.monotonic()
    for action in PROGRAM:
        obs, _, _, _ = env.step(action)
        state = env.get_sim_state()
        if filter_calls:  # the filter's last output must be what the simulator applies
            ctrl_ok &= bool(np.array_equal(env.sim.data.ctrl[robot._ref_joint_actuator_indexes],
                                           filter_calls[-1][3]))
        steps.append({"state": _digest(state), "eef": obs["robot0_eef_pos"].tolist(),
                      "gripper": obs["robot0_gripper_qpos"].tolist(),
                      "qvel_max": float(np.max(np.abs(env.sim.data.qvel))),
                      **({"image": _digest(obs["agentview_image"]),
                          "wrist": _digest(obs["robot0_eye_in_hand_image"])} if render else {})})

    recursion_ok, first_ok, filters = True, True, {}
    for key, alpha, commanded, out in filter_calls:
        previous = filters.get(key)
        if previous is None:
            first_ok &= bool(np.array_equal(out, commanded))
        else:
            recursion_ok &= bool(np.array_equal(out, previous + alpha * (commanded - previous)))
        filters[key] = out
    print("EAQ_CHECK " + json.dumps({
        "config": config, "installed": installed, "classes_untouched": untouched,
        "global_random": _digest(np.random.get_state()[1]), "seconds": round(time.monotonic() - started, 1),
        "steps": steps, "substep_eef": [eef.tolist() for eef, _ in substeps],
        "substep_torque": [torque.tolist() for _, torque in substeps],
        "filter": {"calls": len(filter_calls), "filters": len(filters), "first_is_command": first_ok,
                   "recursion_exact": recursion_ok, "ctrl_is_output": ctrl_ok,
                   "alpha": filter_calls[0][1] if filter_calls else None}}))


def run_condition(name, base, **overrides):
    config = {**base, **overrides, "name": name}
    result = subprocess.run([sys.executable, __file__, "--child", json.dumps(config)],
                            capture_output=True, text=True)
    line = next((line for line in result.stdout.splitlines() if line.startswith("EAQ_CHECK ")), None)
    if result.returncode != 0 or line is None:
        raise RuntimeError(f"{name} failed:\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}")
    return json.loads(line[len("EAQ_CHECK "):])


def same_states(a, b):
    return [step["state"] for step in a["steps"]] == [step["state"] for step in b["steps"]]


def lag_metrics(nominal, lagged, substeps_per_step):
    nom, lag = np.array(nominal["substep_eef"]), np.array(lagged["substep_eef"])
    steps_nom = np.array([step["eef"] for step in nominal["steps"]])
    steps_lag = np.array([step["eef"] for step in lagged["steps"]])
    deviation = np.linalg.norm(steps_lag - steps_nom, axis=1) * 1000.0
    # Delay on the "up" segment: the shift of the nominal height curve that best matches the lagged one.
    start, end = (index * substeps_per_step for index in UP)
    z_nom, z_lag = nom[:, 2], lag[:, 2]
    shifts = range(0, 6 * substeps_per_step)
    errors = [float(np.mean(np.abs(z_lag[start:end] - z_nom[start - shift:end - shift]))) for shift in shifts]
    best = int(np.argmin(errors))
    return {"eef_deviation_mm": {"max": round(float(deviation.max()), 2), "mean": round(float(deviation.mean()), 2),
                                 "final": round(float(deviation[-1]), 2)},
            "up_segment_delay_ms": round(best * 2.0, 1),
            "up_segment_residual_mm": round(errors[best] * 1000.0, 3),
            "up_rise_mm": {"nominal": round(float(z_nom[end - 1] - z_nom[start]) * 1000, 1),
                           "lagged": round(float(z_lag[end - 1] - z_lag[start]) * 1000, 1)},
            "qvel_max": round(max(step["qvel_max"] for step in lagged["steps"]), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--out", help="write the summary here as JSON")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--lags", type=float, nargs="*", default=[5.0, 10.0, 20.0, 40.0], help="tau values in ms")
    parser.add_argument("--noise", type=float, default=0.02, help="camera noise std for its checks (0 skips them)")
    args = parser.parse_args()
    if args.child:
        child(json.loads(args.child))
        return 0

    base = {"suite": args.suite, "task": args.task, "trial": args.trial, "lag_ms": 0.0, "noise_std": 0.0,
            "noise_seed": 0, "render": False}
    nominal = run_condition("nominal", base)
    substeps_per_step = len(nominal["substep_eef"]) // len(PROGRAM)
    checks = {
        "nominal_repeatable": same_states(nominal, run_condition("nominal_again", base)),
        "bypass_classes_untouched": nominal["classes_untouched"],
        "bypass_nothing_installed": nominal["installed"] == {"actuator_lag": None, "camera_noise": None},
        "substeps_per_policy_step": substeps_per_step,
    }
    if args.noise > 0:
        rendered = run_condition("nominal_rendered", base, render=True)
        noisy = run_condition("noise", base, noise_std=args.noise, noise_seed=11)
        noisy_again = run_condition("noise_again", base, noise_std=args.noise, noise_seed=11)
        noisy_other = run_condition("noise_other_seed", base, noise_std=args.noise, noise_seed=12)
        checks.update({
            "noise_states_unchanged": same_states(rendered, noisy) and same_states(nominal, rendered),
            "noise_global_random_unchanged": noisy["global_random"] == rendered["global_random"],
            "noise_changes_images": all(a["image"] != b["image"] and a["wrist"] != b["wrist"]
                                        for a, b in zip(rendered["steps"], noisy["steps"])),
            "noise_repeatable": [s["image"] for s in noisy["steps"]] == [s["image"] for s in noisy_again["steps"]],
            "noise_seed_matters": noisy["steps"][0]["image"] != noisy_other["steps"][0]["image"],
        })
    lags = {}
    for tau in args.lags:
        lagged = run_condition(f"lag_{tau:g}ms", base, lag_ms=tau)
        lags[f"{tau:g}"] = {**lagged["filter"], **lag_metrics(nominal, lagged, substeps_per_step),
                            "states_differ": not same_states(nominal, lagged)}
    checks["lag_filter_exact"] = all(entry["first_is_command"] and entry["recursion_exact"]
                                     and entry["ctrl_is_output"] for entry in lags.values())
    passed = all(value for key, value in checks.items() if key != "substeps_per_policy_step")
    summary = {"passed": passed, "checks": checks, "lags": lags,
               "program": {"policy_steps": len(PROGRAM), "seconds": nominal["seconds"]},
               "suite": args.suite, "task": args.task, "trial": args.trial}
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
