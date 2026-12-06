# Embodiment-Aware Quantization

Investigating how sensing conditions and actuator dynamics should influence
precision allocation in pretrained world-action models.

## Research question

At a fixed deployment resource budget, can calibration that accounts for sensor
uncertainty and mechanical response preserve closed-loop task performance better
than conventional or action-sensitive quantization?

## Scope

- Pretrained policies evaluated in simulation.
- Controlled camera corruption and actuator-response perturbations.
- Static mixed-precision allocation per deployment configuration.
- Comparisons at matched resource budgets and calibration-data access.

The initial study tests whether deployment conditions change module sensitivity
enough to make a different precision allocation useful. Condition-specific
allocations will be compared with a universal allocation across conditions.

## Status

Early research development. The cost of an existing 3-bit release has been
measured on two LIBERO suites; no results yet on precision allocation.

The first feasibility target is the released Pi 0.5 pipeline from
[ActQuant](https://github.com/arashakb/ActQuant) on LIBERO. ActQuant allocates
precision by action sensitivity, which makes it the natural action-sensitive
comparison and starting point for this study. World-action models such as
[LaWAM](https://github.com/RLinf/LaWAM) remain a later target.

As of 2026-09-29, ActQuant's released 3-bit Pi 0.5 checkpoint runs closed-loop
on LIBERO through ActQuant's policy server and openpi's LIBERO client, both
unmodified, on a free Google Colab T4. On the full `libero_spatial` suite (50
trials per task, 500 episodes) it succeeded in 489 episodes, 97.8% (95% Wilson
interval 96.1–98.8%). ActQuant reports 98.2%. With MuJoCo rendering on the GPU,
an episode takes about 19 s, so a suite fits in one Colab session. Next are
`libero_10`, and a full-precision reference model on the same runtime.

As of 2026-10-03, ActQuant's runtime runs an FP16 model on the T4 after a
loader patch. The release turned out to be made from `lerobot/pi05_libero_base`,
not the checkpoint its scripts name. As of 2026-10-30, the FP16 and Q8_0
references exported from that checkpoint succeeded in 9 and 10 of 10
`libero_spatial` smoke-test episodes, on starting scenes the 3-bit release
solved 10 of 10. On the full `libero_spatial` suite, FP16 also succeeded in
489 of 500 episodes; paired on the same initial states, the two models
disagreed 7 times each way (McNemar p = 1.0), so 3-bit quantization costs
nothing measurable there.

As of 2026-12-03, the 3-bit release succeeded in 440 of 500 `libero_10`
episodes, 88.0% (95% Wilson interval 84.9–90.6%); ActQuant reports 87.2%. Most
failures fall on two of the ten tasks. Repeating 41 of the episodes changed
one outcome, so episodes are not exactly repeatable.

As of 2026-12-06, FP16 succeeded in 464 of the same 500 `libero_10` episodes,
92.8% (95% Wilson interval 90.2–94.8%). Of the 68 episodes where the models
disagreed, FP16 won 46 and the 3-bit release 22 (exact McNemar p = 0.005): the
first measurable cost of 3-bit quantization here, 4.8 points. The gap comes
mostly from two tasks, and the two models did not run on identical machines.
See [the reference-model notes](docs/reference-models.md). Next is the
perturbation harness: actuator lag and camera noise, each checked to change
nothing when set to zero. Run-to-run variation will be measured alongside.

## Cloud validation

ActQuant's Pi 0.5 runtime is compiled by
[a GitHub Actions workflow](.github/workflows/actquant-build.yml) and
published as a release, one build per GPU architecture. Cloud GPU hosts only
download and run it.

- **LIBERO rollouts: Google Colab.** `cloud/colab_libero.py` runs
  [the rollout script](scripts/libero_rollout.py) on a Colab T4 through the
  Colab CLI and copies each run back. See the [Colab guide](docs/colab.md).
- **Environment checks: Molab.** [Molab](https://molab.marimo.io/), marimo's
  hosted notebook service, was the first target.
  - [The preflight notebook](notebooks/01_molab_preflight.py) checks GPU
    execution, headless rendering, model access, and whether ActQuant's
    pipeline can be built.
  - [The runtime notebook](notebooks/02_actquant_build.py) fetches the pinned
    package, downloads the 3-bit checkpoint, and runs one CUDA inference.
  - [The LIBERO rollout notebook](notebooks/03_libero_rollout.py) ran the
    first successful episodes. Molab's sandboxes reset a few minutes after
    starting, so rollouts moved to Colab. See the [Molab guide](docs/molab.md).
- **LIBERO rollouts: Modal.** `cloud/modal_libero.py` runs the same script on
  Modal T4s, one container per group of tasks in parallel, so a `libero_10`
  suite takes about 40 minutes instead of 6 hours. See the
  [Modal guide](docs/modal.md).
- **Other options.** The earlier [Kaggle preflight](docs/kaggle.md) remains
  available.

## Experimental approach

1. Reproduce a reference policy on a defined task subset.
2. Validate sensing and actuator perturbations independently.
3. Measure quantization sensitivity across deployment conditions.
4. Compare precision allocations using held-out, paired episodes.
5. Report task success, uncertainty, and measured deployment resources.

See [the evaluation protocol](docs/evaluation-protocol.md) for comparison and
reporting requirements.
