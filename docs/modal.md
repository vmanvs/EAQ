# Modal LIBERO rollouts

`cloud/modal_libero.py` runs [the rollout script](../scripts/libero_rollout.py)
on [Modal](https://modal.com/), with one GPU container per group of a suite's
tasks, in parallel. A `libero_10` suite that takes about 6 hours on one Colab
T4 takes about 40 minutes on ten Modal T4s.

```bash
modal run --detach cloud/modal_libero.py --suite libero_10 --model actquant-3bpw --trials 50
modal volume get eaq-libero runs/<run name> ./runs/modal
```

## How it works

1. **Image.** Debian 13 with Python 3.13, the same base the runtime package is
   built in, so `pi05.so` imports. The slim base lacks two things Colab has:
   `libgomp1` (ggml's CPU backend links OpenMP) and `g++` (the toolkit stage
   compiles a CUB probe with nvcc, which needs a host compiler).
2. **Setup layer.** The runtime and client stages need no GPU, so they run
   once when the image is built: CUDA runtime wheels, the prebuilt package,
   the 3-bit checkpoint, the Python 3.8 client venv and LIBERO. Changing
   anything in `scripts/` or `requirements/` rebuilds this layer, which takes
   about 2 minutes.
3. **`evaluate`, one container per shard.** Each container repeats the runtime
   and client stages as checks, then installs the server venv, starts the
   policy server on the GPU and runs openpi's `main.py` on its tasks only
   (`libero_rollout.py --tasks`).
4. **`merge`.** Joins the shards' `episodes.jsonl` into
   `<run>/<suite>/episodes.jsonl`, ordered by task and trial.

References (`--model fp16` or `q8`) are exported once, by `prepare` on a CPU
container (4 cores, 16 GiB), into `cache/` on the `eaq-libero` Volume, as
Colab keeps them on Drive.

Each container writes its run folder to its own disk, and copies new or
changed files to the Volume every 5 minutes and at the end, committing each
time. Writing the run directly on the Volume failed once: a rename of
`progress.tmp` to `progress.json` found the `.tmp` file gone, and the
exception stopped the thread that reads the client's output, so the run
silently stopped recording episodes. `libero_rollout.py` now also keeps that
thread alive if handling a line fails.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--suite` | `libero_spatial` | One suite |
| `--model` | `actquant-3bpw` | Or `fp16`, `q8` |
| `--trials` | 1 | Trials per task, 1–50 |
| `--shards` | 10 | Containers; each takes every n-th task |
| `--tasks` | all | Comma-separated task indices, e.g. `6,7,8,9` to finish a run that stopped |
| `--client-threads` | 1 | Thread cap for the client |

Sharding is by task, not by trial. LIBERO reseeds numpy's global RNG when
`main.py` creates a task's environment, so a task's episodes are the same
whichever tasks run before it. Splitting one task's trials would not
reproduce them, because each trial's randomness depends on the trials before
it in that task.

## GPU choice

`GPU` and `PIN` at the top of the script select the GPU type and its runtime
package: T4 with `actquant-prebuilt-sm75.json` (default), or L4 with
`actquant-prebuilt-sm89.json`. All models in one comparison must run on the
same GPU type: kernels and their rounding differ between architectures, and
LIBERO's closed loop can turn that into different outcomes.

T4s are the default because Colab's GPU is a T4, so Modal and Colab runs pair.
Task 6 of `libero_10` gave the same outcomes on both for its first 6 trials,
each taking 0.85 times as long on Modal: the same trajectories on a faster
CPU (see [the reference-model notes](reference-models.md#7-the-3-bit-release-on-libero_10)).

On 2026-11-20 an L4 request waited in Modal's queue for 18 minutes and more,
while T4s started at once.

## Cost

Modal bills per second while containers run. An `evaluate` container is a
T4 (about $0.59/h) with 2 cores and 16 GiB (about $0.22/h), so about $0.81
per hour.

| Work | Containers | Time | Approximate cost |
| --- | --- | --- | --- |
| `libero_10` tasks 6–9, 50 trials | 4 T4 | about 40 min | $2 |
| `libero_10`, full, 50 trials | 10 T4 | about 40 min | $5–6 |

Image builds run on Modal's builders and cost little. Afterwards, check that
nothing is left running:

```bash
modal app list
modal container list
```

and stop a leftover app with `modal app stop --yes <app id>`.

## Observed Modal environment

Observed on 2026-12-03.

| Item | Observation |
| --- | --- |
| GPU | Tesla T4, 15 GB, compute capability 7.5 |
| Driver | 620.70.06 |
| Rendering | The client stage's `egl-nvidia` backend renders on the T4, as on Colab |
| Inference | pi05 506–523 ms per call (p50), against 554 ms on Colab |

When a task's environment is closed, robosuite's EGL context prints
`EGLError ... EGL_NOT_INITIALIZED` tracebacks marked "Exception ignored".
They come from cleanup after the task has finished and do not affect results.
