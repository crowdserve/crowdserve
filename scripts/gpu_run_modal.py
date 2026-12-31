"""Run the GPU tests and benchmarks on Modal and download the results (D-049).

python -m modal run --detach scripts/gpu_run_modal.py
python -m modal run --detach scripts/gpu_run_modal.py --only step,sweep,prefix
python -m modal run --detach scripts/gpu_run_modal.py --only change,step
python -m modal run --detach scripts/gpu_run_modal.py --only mixed
python -m modal run scripts/gpu_run_modal.py --download-only
"""

import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

import modal

LOCAL_REPO = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/repo")
REPO = "/repo"
WEIGHTS = "/weights"
RESULTS = "/results"
HOUR = 3600
LOG_FOLDER = "gpu-run-logs"
BEFORE = "/before"
VERSIONS = "/versions"

results = modal.Volume.from_name("crowdserve-gpu-results", create_if_missing=True)
base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "git")
    .pip_install("torch", "transformers", "safetensors", "huggingface_hub", "triton", "numpy")
    .run_commands(f"hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir {WEIGHTS}")
)


def with_repo(image: modal.Image) -> modal.Image:
    ignore = [".git", ".venv", "venv", "build", "build-tests", "models", "**/__pycache__"]
    ignore.append(LOG_FOLDER)
    return image.add_local_dir(LOCAL_REPO, REPO, copy=True, ignore=ignore).run_commands(
        f"cd {REPO} && pip install -e '.[dev,cuda]'"
    )


app = modal.App("crowdserve-gpu-run", image=with_repo(base_image))

BENCHMARKS = {
    "multi-turn": "benchmarks/benchmark_multi_turn.py",
    "router": "benchmarks/benchmark_router.py",
    "step": "benchmarks/benchmark_step.py",
    "sweep": "benchmarks/benchmark_engine.py --parts sweep hugging-face",
    "mixed": "benchmarks/benchmark_engine.py --parts mixed",
    "prefix": "benchmarks/benchmark_engine.py --parts prefix-cache runtime",
}
CHANGE = "change"


def run_logged(command: str, folder: Path, name: str, commit: str) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    environment = f"export CROWDSERVE_WEIGHTS={WEIGHTS} CROWDSERVE_COMMIT={commit}"
    script = f"set -e; nvidia-smi; cd {REPO}; {environment}; {command}"
    with (folder / f"{name}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            ["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in process.stdout:
            print(f"[{name}] {line}", end="", flush=True)
            log.write(line)
        code = process.wait()
        log.write(f"exit code {code}\n")
    results.commit()
    return code


def change_command(before_commit: str, archive: bytes) -> str:
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(BEFORE, filter="data")
    install = "pip install --quiet --no-deps --target"
    return (
        f"pip uninstall --quiet --yes crowdserve; {install} {VERSIONS}/before {BEFORE}; "
        f"{install} {VERSIONS}/after {REPO}; export PYTHONPATH={VERSIONS}/after; "
        f"python benchmarks/benchmark_engine.py --parts hugging-face --model {WEIGHTS}; "
        f"python benchmarks/benchmark_change.py --before {VERSIONS}/before "
        f"--after {VERSIONS}/after --before-commit {before_commit}"
    )


@app.function(gpu="A10", cpu=8, memory=24576, timeout=3 * HOUR, volumes={RESULTS: results})
def run_tests(run: str, commit: str) -> int:
    check = "import torch; assert torch.cuda.is_available(), 'CUDA is not available'"
    command = f'python -c "{check}"; python -m pytest -m "gpu or hf_weights" -v -rsP --tb=short'
    return run_logged(command, Path(RESULTS) / run, "tests", commit)


@app.function(gpu="A10", cpu=8, memory=24576, timeout=4 * HOUR, volumes={RESULTS: results})
def run_benchmark(name: str, run: str, commit: str, before: tuple[str, bytes] | None) -> int:
    folder = Path(RESULTS) / run
    benchmark = change_command(*before) if name == CHANGE else f"python {BENCHMARKS[name]}"
    command = (
        f"rm -rf benchmarks/results; {benchmark} --model {WEIGHTS}; "
        f"cp benchmarks/results/* {folder}/"
    )
    return run_logged(command, folder, name, commit)


@app.function(timeout=8 * HOUR)
def run_everything(
    run: str, commit: str, benchmarks: list[str], before: tuple[str, bytes] | None
) -> dict[str, int]:
    codes = {"tests": run_tests.remote(run, commit)}
    if codes["tests"] == 0:
        calls = {name: run_benchmark.spawn(name, run, commit, before) for name in benchmarks}
        codes |= {name: call.get() for name, call in calls.items()}
    print(f"exit codes: {codes}")
    return codes


def save_results() -> Path | None:
    runs = sorted({entry.path.strip("/").split("/")[0] for entry in results.listdir("/")})
    if not runs:
        print("No results yet.")
        return None
    target = LOCAL_REPO / LOG_FOLDER
    target.mkdir(exist_ok=True)
    for entry in results.listdir(runs[-1]):
        name = PurePosixPath(entry.path).name
        folder = target if name.endswith(".log") else LOCAL_REPO / "benchmarks" / "results"
        with (folder / name).open("wb") as output:
            for chunk in results.read_file(entry.path):
                output.write(chunk)
        print(f"saved {(folder / name).relative_to(LOCAL_REPO)}")
    return target


def print_outcome(codes: dict[str, int]) -> None:
    for name, code in codes.items():
        print(f"{name}: {'OK' if code == 0 else f'FAILED (exit code {code})'}")
    print(f"Logs are in {LOG_FOLDER}/")


def git(*arguments: str) -> bytes:
    command = ["git", "-C", str(LOCAL_REPO), *arguments]
    return subprocess.run(command, capture_output=True, check=True).stdout


def new_run() -> tuple[str, str]:
    commit = git("rev-parse", "--short", "HEAD").decode().strip()
    return f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{commit}", commit


def code_before(reference: str) -> tuple[str, bytes]:
    commit = git("merge-base", "HEAD", reference).decode().strip()
    if commit == git("rev-parse", "HEAD").decode().strip():
        sys.exit(f"nothing to compare: this branch has no commits after {reference}")
    return commit[:7], git("archive", "--format=tar", commit)


@app.local_entrypoint()
def main(download_only: bool = False, only: str = "", before: str = "origin/main") -> None:
    if download_only:
        save_results()
        return

    benchmarks = only.split(",") if only else list(BENCHMARKS)
    choices = [*BENCHMARKS, CHANGE]
    unknown = [name for name in benchmarks if name not in choices]
    if unknown:
        sys.exit(f"unknown benchmark {', '.join(unknown)}; choose from {', '.join(choices)}")
    old = code_before(before) if CHANGE in benchmarks else None

    run, commit = new_run()
    codes = run_everything.remote(run, commit, benchmarks, old)
    save_results()

    print_outcome(codes)
    if codes["tests"] != 0:
        print("The tests failed, so the benchmarks were not started.")
    sys.exit(0 if all(code == 0 for code in codes.values()) else 1)
