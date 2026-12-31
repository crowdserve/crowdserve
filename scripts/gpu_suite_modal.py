"""Run the full benchmark suite on Modal, for example overnight (D-075).

This starts the suite in the cloud and ends, so the computer can be turned off afterwards. Finished
steps are kept: `--resume` continues the last run and only does what is missing.

python benchmarks/suite_plan.py
python scripts/gpu_suite_modal.py --quick
python scripts/gpu_suite_modal.py
python scripts/gpu_suite_modal.py --status
python scripts/gpu_suite_modal.py --download
python scripts/gpu_suite_modal.py --resume
python -m modal app stop crowdserve-suite
"""

import argparse
import io
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import modal
from gpu_compare_modal import ENGINES, NANO_VLLM_COMMIT, engines_image, install
from gpu_run_modal import (
    HOUR,
    LOCAL_REPO,
    LOG_FOLDER,
    REPO,
    RESULTS,
    WEIGHTS,
    git,
    new_run,
    with_repo,
)
from modal.volume import FileEntryType

sys.path.insert(0, str(LOCAL_REPO / "benchmarks"))
from suite_plan import BUDGET_DOLLARS, QUICK_BUDGET_DOLLARS, Job, dollars, estimate, plan, run_jobs

NAME = "crowdserve-suite"
DATA = "/data"
CONTAINERS = 4
QUICK_CONTAINERS = 2
ALIVE_SECONDS = 60
DATASETS = {
    "gsm8k-test.jsonl": (
        (
            "https://raw.githubusercontent.com/openai/grade-school-math/master/"
            "grade_school_math/data/test.jsonl"
        ),
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
    "azure-conversations.csv": (
        (
            "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
            "AzureLLMInferenceTrace_conv.csv"
        ),
        "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8",
    ),
}


def download(name: str) -> str:
    """Part of the image, so nothing is downloaded at night. Another file stops the build."""
    url, checksum = DATASETS[name]
    path = f"{DATA}/{name}"
    return (
        f'mkdir -p {DATA} && python -c "import urllib.request; '
        f"urllib.request.urlretrieve('{url}', '{path}')\" && "
        f"echo '{checksum}  {path}' | sha256sum --check"
    )


saved = modal.Volume.from_name("crowdserve-suite-results", create_if_missing=True)
image = with_repo(
    engines_image.pip_install("cmake", "pybind11").run_commands(*map(download, DATASETS))
).run_commands(
    install("crowdserve", f"crowdserve[cuda] @ file://{REPO}"),
    f"cd {REPO} && cmake -S . -B build-tests -DCROWDSERVE_BUILD_TESTS=ON "
    '-DPython_EXECUTABLE="$(which python)" '
    '-Dpybind11_DIR="$(python -m pybind11 --cmakedir)" && '
    "cmake --build build-tests --parallel 4",
)
image = image.env(
    {"PYTHONPATH": f"{REPO}/scripts:{REPO}/benchmarks", "NANO_VLLM_COMMIT": NANO_VLLM_COMMIT}
)
app = modal.App(NAME, image=image)


@app.function(
    gpu="A10",
    cpu=8,
    memory=32768,
    timeout=5 * HOUR,
    max_containers=CONTAINERS,
    volumes={RESULTS: saved},
)
def run_one(name: str, run: str, commit: str, quick: bool, call: str) -> None:
    """After a failure the next job gets a new container, in case this machine is the reason.

    If Modal takes the machine away, it calls this again on another one, with the same values.
    """
    from suite import Where, run_job

    os.environ["CROWDSERVE_COMMIT"] = commit
    folder = Path(RESULTS) / run
    where = Where(WEIGHTS, Path(ENGINES), Path(DATA), folder, Path("/tmp/crowdserve-suite"))
    (job,) = [job for job in plan(quick) if job.name == name]
    finished = False
    try:
        subprocess.run(["nvidia-smi"], check=True)
        finished = run_job(job, where, quick, saved.commit, call)
    finally:
        if not finished:
            modal.experimental.stop_fetching_inputs()


@app.function(timeout=20 * HOUR, nonpreemptible=True, volumes={RESULTS: saved})
def run_suite(run: str) -> dict[str, str]:
    """Hands out the jobs. It runs in the cloud, on a machine that is not taken away."""
    from suite import is_job_finished, is_lost, read_json, spent_dollars
    from suite_report import write_report

    saved.reload()
    folder = Path(RESULTS) / run
    settings = read_json(folder / "run.json")
    quick = settings["quick"]

    volume, done = threading.Lock(), threading.Event()

    def reloaded() -> Path:
        with volume:
            saved.reload()
        return folder

    def run_on_gpu(job: Job) -> bool:
        call = f"{job.name}-{uuid.uuid4().hex[:8]}"
        run_one.remote(job.name, run, settings["commit"], quick, call)
        return is_lost(reloaded(), job, call)

    def show_life() -> None:
        while not done.wait(ALIVE_SECONDS):
            with volume:
                (folder / "alive.txt").write_text(str(time.time()))
                saved.commit()

    threading.Thread(target=show_life, daemon=True).start()
    problems = run_jobs(
        plan(quick, settings["only"]),
        run=run_on_gpu,
        is_finished=lambda job: is_job_finished(reloaded(), job),
        spent=lambda: spent_dollars(reloaded()),
        budget=settings["budget"],
        containers=QUICK_CONTAINERS if quick else CONTAINERS,
    )
    done.set()
    write_report(reloaded())
    with volume:
        (folder / "alive.txt").unlink(missing_ok=True)
        saved.commit()
    print(f"unfinished jobs: {problems or 'none'}")
    return problems


@app.function(timeout=HOUR, volumes={RESULTS: saved})
def report_again(run: str) -> None:
    from suite_report import write_report

    write_report(Path(RESULTS) / run)
    saved.commit()


def in_cloud(name: str) -> modal.Function:
    """A function of the deployed app. It does not stop when this computer disconnects."""
    return modal.Function.from_name(NAME, name)


def last_run() -> str | None:
    runs = {entry.path.strip("/").split("/")[0] for entry in saved.listdir("/")}
    return max(runs, default=None)


def read_settings(run: str) -> dict:
    return json.loads(b"".join(saved.read_file(f"{run}/run.json")))


def is_running(run: str) -> bool:
    try:
        moment = float(b"".join(saved.read_file(f"{run}/alive.txt")))
    except (FileNotFoundError, ValueError):
        return False
    return time.time() - moment < 5 * ALIVE_SECONDS


def download_run(run: str) -> None:
    """Everything goes to the log folder, and the reports also to `benchmarks/results`."""
    target = LOCAL_REPO / LOG_FOLDER / run
    settings = read_settings(run)
    for entry in saved.listdir(run, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        path = target / Path(entry.path.strip("/")).relative_to(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as output:
            for chunk in saved.read_file(entry.path):
                output.write(chunk)
    print(f"All files are in {target.relative_to(LOCAL_REPO)}/")
    if settings["quick"]:
        return
    results = LOCAL_REPO / "benchmarks" / "results"
    day = f"{run[:4]}-{run[4:6]}-{run[6:8]}"
    copies = {
        target / "report.md": f"{day}-{settings['commit']}-suite.md",
        target / "report-data.json": f"{day}-{settings['commit']}-suite.json",
    }
    copies |= {path: path.name for path in (target / "reports").glob("*")}
    for source, name in copies.items():
        if source.exists():
            (results / name).write_bytes(source.read_bytes())
            print(f"saved benchmarks/results/{name}")


def show_status(run: str) -> None:
    settings = read_settings(run)
    names = {Path(entry.path).name for entry in saved.listdir(run)}
    steps = [step.id for job in plan(settings["quick"], settings["only"]) for step in job.steps]
    missing = [step for step in steps if f"{step}.json" not in names]
    usage = [
        json.loads(b"".join(saved.read_file(f"{run}/{name}")))
        for name in names
        if name.startswith("usage-")
    ]
    spent = dollars(sum(machine["minutes"] for machine in usage))
    print(f"Run {run} is {'still going' if is_running(run) else 'not running'}.")
    print(f"{len(steps) - len(missing)} of {len(steps)} steps are finished, about ${spent:.2f}.")
    print(
        f"Machines that were taken away or are working now: {sum(not m.get('ended') for m in usage)}"
    )
    if missing:
        print(f"Not finished: {', '.join(missing)}")


def start(run: str, settings: dict) -> None:
    print(estimate(plan(settings["quick"], settings["only"])))
    print(f"Run {run}, at most ${settings['budget']:.0f}.")
    with modal.enable_output():
        app.deploy()
    with saved.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(json.dumps(settings).encode()), f"/{run}/run.json")
        batch.put_file(io.BytesIO(str(time.time()).encode()), f"/{run}/alive.txt")
    in_cloud("run_suite").spawn(run)
    print("Started. It runs in the cloud, so this computer can be turned off.")
    print("  How far it is:    python scripts/gpu_suite_modal.py --status")
    print("  Get the results:  python scripts/gpu_suite_modal.py --download")
    print(f"  Stop it:          python -m modal app stop {NAME}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="a trial of about an hour")
    parser.add_argument("--only", default="", help="some parts, such as load,crowd")
    parser.add_argument("--budget", type=float, default=0, help="the most dollars to spend")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true", help="only run what is missing")
    action.add_argument("--status", action="store_true")
    action.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    last = last_run()
    if last is None and (args.resume or args.status or args.download):
        sys.exit("There is no run yet.")
    if args.status:
        show_status(last)
        return
    if args.download:
        try:
            in_cloud("report_again").remote(last)
        except modal.exception.NotFoundError:
            print("The app is stopped, so the report is not written again.")
        download_run(last)
        show_status(last)
        return

    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("There are changes without a commit. Commit them first, so the results fit it.")
    if last is not None and is_running(last):
        sys.exit("The last run is still going. If you stopped it, wait five minutes.")
    run, commit = new_run()
    if args.resume:
        run, settings = last, read_settings(last)
        if settings["commit"] != commit:
            sys.exit(f"The last run used commit {settings['commit']}, this is {commit}.")
        settings["budget"] = args.budget or settings["budget"]
    else:
        settings = {
            "commit": commit,
            "quick": args.quick,
            "only": args.only.split(",") if args.only else [],
            "budget": args.budget or (QUICK_BUDGET_DOLLARS if args.quick else BUDGET_DOLLARS),
        }
    start(run, settings)


if __name__ == "__main__":
    main()
