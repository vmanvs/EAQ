"""LIBERO rollouts of Pi 0.5 on Modal GPUs (T4 by default), one container per shard of a suite's tasks.

Runs scripts/libero_rollout.py unchanged. The container image already holds the runtime stage
(CUDA runtime wheels, the prebuilt package for GPU, the 3-bit checkpoint) and the client stage
(Python 3.8 venv, LIBERO), so a run only repeats those stages as checks, then installs the server
venv, starts the policy server on the GPU and runs openpi's main.py on its tasks.

    modal run --detach cloud/modal_libero.py --suite libero_10 --model actquant-3bpw --trials 50
    modal volume get eaq-libero runs/<run name> ./runs/modal

Sharding is by task (libero_rollout.py --tasks): each task's episodes are the same as in a full
run, because LIBERO reseeds numpy's global RNG when main.py creates a task's environment. A suite's
ten tasks go to --shards containers in parallel; each takes a few minutes of setup.

The references (--model fp16 or q8) are exported once, on a CPU container, from the 3-bit
release's base checkpoint and kept in the `eaq-libero` Volume under cache/, as on Colab's Drive.
Run folders go to the same Volume, committed every few minutes so a crash still leaves evidence.

All models of one comparison must run on the same GPU type: kernels and their rounding differ
between architectures, and LIBERO's closed loop can turn that into different outcomes.

No secrets: the checkpoints and the GitHub release are public. Editing anything in scripts/ or
requirements/ rebuilds the setup layer of the image (about 10 minutes, once).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import modal


APP_NAME = "eaq-libero"
REPO = Path(__file__).resolve().parents[1]
WORK = "/opt/eaq-work"  # EAQ_WORK_DIR: shared by actquant_build.py and libero_rollout.py
# T4 (sm_75), as on Colab, so Modal shards pair with Colab runs; for an L4 use "L4" and
# actquant-prebuilt-sm89.json (requirements/actquant-prebuilt.json is Molab's sm_120).
PIN = "actquant-prebuilt-sm75.json"
GPU = "T4"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MODELS = ("actquant-3bpw", "fp16", "q8")  # libero_rollout.py's CHECKPOINTS
TASKS_PER_SUITE = 10
CACHE = "/results/cache"
COMMIT_SECONDS = 300

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)

image = (
    # The runtime was built in this image (Debian 13, glibc 2.41, Python 3.13), so pi05.so imports.
    modal.Image.from_registry("python:3.13-slim-trixie")
    # libgomp1: ggml's CPU backend in the package links OpenMP. g++: on a GPU, the toolkit stage
    # compiles a CUB probe with nvcc, which needs a host compiler. The slim image lacks both; Colab has them.
    .apt_install("git", "ca-certificates", "libgomp1", "g++",
                 "libegl1", "libegl-mesa0", "libgl1", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("huggingface_hub==0.34.4", "uv==0.12.15")
    .env({"EAQ_WORK_DIR": WORK, "PYTHONUNBUFFERED": "1"})
    # Setup layer: the runtime and client stages need no GPU, so they run once at image build.
    .add_local_dir(REPO / "scripts", "/setup/scripts", copy=True, ignore=["__pycache__"])
    .add_local_dir(REPO / "requirements", "/setup/requirements", copy=True)
    .run_commands(f"python /setup/scripts/libero_rollout.py --output /setup/run --stages runtime client "
                  f"--prebuilt-pin /setup/requirements/{PIN}")
    # The files a run uses, mounted at start: edits here do not rebuild anything.
    .add_local_dir(REPO / "scripts", "/repo/scripts", ignore=["__pycache__"])
    .add_local_dir(REPO / "requirements", "/repo/requirements")
)


def _mirror(source: Path, target: Path):
    """Copy files under source that are new or changed (by size and mtime) to target."""
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        destination = target / path.relative_to(source)
        try:
            stat = path.stat()
            if destination.is_file():
                existing = destination.stat()
                if existing.st_size == stat.st_size and int(existing.st_mtime) == int(stat.st_mtime):
                    continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        except OSError:  # a file replaced or removed mid-copy is caught by the next mirror
            pass


def _run_committing(command, local: Path | None = None, remote: Path | None = None):
    """Run command, committing the Volume every COMMIT_SECONDS and at the end.

    With local and remote, the command writes to local disk and its files are mirrored to remote on
    the Volume before each commit: renaming a file on the Volume while a commit runs can lose it (a
    progress.tmp -> progress.json rename failed this way), and local disk has no such problem.
    """
    process = subprocess.Popen(command)  # its log lines go to the Modal logs

    def sync_and_commit():
        if local is not None:
            _mirror(local, remote)
        volume.commit()

    def commit_until_done():
        while True:
            try:
                process.wait(timeout=COMMIT_SECONDS)
                return
            except subprocess.TimeoutExpired:
                sync_and_commit()

    committer = threading.Thread(target=commit_until_done, daemon=True)
    committer.start()
    process.wait()
    committer.join()
    sync_and_commit()
    return process.returncode


def _report(output):
    try:
        return json.loads((output / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# The export reads the 14.5 GB F32 base checkpoint one tensor at a time; on Colab's 12 GB VM it fitted.
@app.function(image=image, cpu=4.0, memory=16384, timeout=3 * 3600, volumes={"/results": volume})
def prepare(model: str, run_name: str) -> dict:
    """Export a reference model into the Volume cache, or check the cached export."""
    output = Path("/results/runs") / run_name / "prepare"
    returncode = _run_committing([sys.executable, "/repo/scripts/libero_rollout.py", "--output", str(output),
                                  "--stages", "runtime", "--model", model, "--model-cache", CACHE,
                                  "--prebuilt-pin", f"/repo/requirements/{PIN}"])
    report = _report(output) or {}
    return {"status": report.get("status", "no report"), "returncode": returncode,
            "error": report.get("stages", {}).get("runtime", {}).get("error")}


# cpu is physical cores (2 vCPU each). The client uses about one core for the simulator and renderer.
@app.function(image=image, gpu=GPU, cpu=2.0, memory=16384, timeout=24 * 3600, volumes={"/results": volume})
def evaluate(suite: str, model: str, trials: int, tasks: list[int], run_name: str, client_threads: int = 1) -> dict:
    shard = "tasks-" + "-".join(map(str, tasks))
    output = Path("/results/runs") / run_name / suite / shard
    local = Path("/tmp/eaq-run") / shard  # written here, mirrored to output
    command = [sys.executable, "/repo/scripts/libero_rollout.py", "--output", str(local),
               "--suites", suite, "--trials", str(trials), "--tasks", ",".join(map(str, tasks)),
               "--model", model, "--client-threads", str(client_threads),
               "--prebuilt-pin", f"/repo/requirements/{PIN}"]
    if model != "actquant-3bpw":
        command += ["--model-cache", CACHE]
    returncode = _run_committing(command, local, output)
    report = _report(local)
    if report is None:
        return {"shard": shard, "status": "no report", "returncode": returncode}
    stages = report.get("stages", {})
    result = stages.get("rollout", {}).get("results", {}).get(suite, {})
    failed = report.get("failed_stage")
    return {"shard": shard, "status": report.get("status"), "returncode": returncode,
            "gpu": report.get("host", {}).get("gpu"),
            **({"failed_stage": failed, "error": stages.get(failed, {}).get("error")} if failed else {}),
            **{key: result.get(key) for key in ("valid", "problems", "episodes", "expected", "successes",
                                               "seconds")},
            "infer_ms": result.get("server", {}).get("infer_ms")}


@app.function(image=image, volumes={"/results": volume})
def merge(run_name: str, suite: str) -> dict:
    """Combine the shards' episodes into <run>/<suite>/episodes.jsonl, ordered by task and trial."""
    volume.reload()
    folder = Path("/results/runs") / run_name / suite
    episodes = []
    for path in sorted(folder.glob("tasks-*/episodes.jsonl")):
        episodes += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    episodes.sort(key=lambda episode: (episode["task_index"], episode["trial"]))
    (folder / "episodes.jsonl").write_text("".join(json.dumps(episode) + "\n" for episode in episodes),
                                           encoding="utf-8")
    volume.commit()
    return {"episodes": len(episodes), "successes": sum(episode["success"] for episode in episodes),
            "exceptions": sum(1 for episode in episodes if episode["exception"])}


def _wilson(successes, n, z=1.959964):
    if not n:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


@app.local_entrypoint()
def main(suite: str = "libero_spatial", model: str = "actquant-3bpw", trials: int = 1, shards: int = 10,
         client_threads: int = 1, tasks: str = ""):
    """One suite and model; --shards containers (1-10) split its tasks (all ten, or --tasks 6,7,8,9) in parallel."""
    if suite not in SUITES:
        raise SystemExit(f"Unknown suite {suite}; choose from {', '.join(SUITES)}.")
    if model not in MODELS:
        raise SystemExit(f"Unknown model {model}; choose from {', '.join(MODELS)}.")
    if not 1 <= trials <= 50:
        raise SystemExit("--trials must be between 1 and 50.")
    try:
        selected = sorted({int(index) for index in tasks.split(",")}) if tasks else list(range(TASKS_PER_SUITE))
    except ValueError:
        raise SystemExit("--tasks takes comma-separated task indices, e.g. 6,7,8,9.")
    if not selected or not all(0 <= index < TASKS_PER_SUITE for index in selected):
        raise SystemExit(f"--tasks must be indices from 0 to {TASKS_PER_SUITE - 1}.")
    shards = min(shards, len(selected))
    if shards < 1:
        raise SystemExit("--shards must be at least 1.")
    run_name = (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-t{trials}-{model}-{suite}"
                + (f"-tasks{'-'.join(map(str, selected))}" if tasks else ""))
    groups = [selected[index::shards] for index in range(shards)]
    print(f"run {run_name}: {suite}, {model}, {trials} trial(s) per task, {shards} {GPU} container(s)")
    print(f"results: modal volume get {APP_NAME} runs/{run_name} ./runs/modal")
    if model != "actquant-3bpw":
        prepared = prepare.remote(model, run_name)
        print("prepare:", json.dumps(prepared))
        if prepared["status"] != "stages_passed":
            raise SystemExit("The reference export failed; see runs/<run>/prepare/report.json in the Volume.")
    summaries = list(evaluate.starmap([(suite, model, trials, tasks, run_name, client_threads) for tasks in groups]))
    for summary in summaries:
        print(json.dumps(summary))
    merged = merge.remote(run_name, suite)
    expected = len(selected) * trials
    valid = all(summary.get("valid") for summary in summaries) and merged["episodes"] == expected
    print(f"{suite} {model}: {merged['successes']}/{merged['episodes']} (expected {expected}), "
          f"Wilson 95% {_wilson(merged['successes'], merged['episodes'])}, valid={valid}")
