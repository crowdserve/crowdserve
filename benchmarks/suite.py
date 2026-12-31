"""Runs one job of the full benchmark suite on this machine (D-075).

Every step runs in its own process with a time limit and gets two attempts. Its result is saved
as soon as it is there, so whatever happens later, finished steps stay and are not run again.

python benchmarks/suite.py --job load-1 --model /weights --engines /engines --data /data \
    --folder results
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from suite_plan import CONTAINER_START_MINUTES, Job, Step, dollars, plan

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "benchmarks" / "results"
MARKER = "CROWDSERVE_SUITE_STEP"
ATTEMPTS = 2
MACHINES = 3
SAVE_SECONDS = 60
STOP_SECONDS = 60
COMPARE = "{python} benchmarks/compare_engines.py --model {model} --engines {engines} --parts "
COMMANDS = {
    "tests-1-gpu": '{python} -m pytest -m "gpu or hf_weights" -v -rs --tb=short',
    "tests-1-python": (
        'CUDA_VISIBLE_DEVICES= {python} -m pytest -m "not gpu and not hf_weights" -q -rs --tb=short'
    ),
    "tests-1-cpp": "ctest --test-dir build-tests --output-on-failure",
    "in-process-1-all": COMPARE + "in-process size {runs}",
    "startup-kept-1-all": COMPARE + "startup-kept --starts {starts}",
    "startup-deleted-1-all": COMPARE + "startup-deleted --starts {starts}",
    "engine-1-decode-step": "{python} benchmarks/benchmark_step.py --model {model}",
    "engine-1-mixed-prefix-runtime": (
        "{python} benchmarks/benchmark_engine.py --model {model} "
        "--parts mixed prefix-cache runtime {runs}"
    ),
    "multi-turn-1-all": "{python} benchmarks/benchmark_multi_turn.py --model {model} {runs}",
    "router-1-all": (
        "{python} benchmarks/benchmark_router.py --model {model} --warmup-runs {warmups} {last}"
    ),
}
FULL_VALUES = {"runs": "", "starts": 3, "warmups": 1, "last": ""}
QUICK_VALUES = {
    "runs": "--warmup-runs 0 --runs 1",
    "starts": 1,
    "warmups": 0,
    "last": "--runs 1",
}


@dataclass(frozen=True)
class Where:
    model: str
    engines: Path
    data: Path
    folder: Path
    work: Path


def write_json(path: Path, value: object) -> None:
    """The file is always complete: readers see the old one until the new one is written."""
    temporary = path.with_name(f".{path.name}.new")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_step_finished(folder: Path, step: Step) -> bool:
    return bool((read_json(folder / f"{step.id}.json") or {}).get("complete"))


def is_job_finished(folder: Path, job: Job) -> bool:
    return all(is_step_finished(folder, step) for step in job.steps)


def read_usage(folder: Path, call: str = "") -> list[dict]:
    """One entry for each machine that worked on a job, or on one call of `run_job`."""
    return [read_json(path) or {} for path in folder.glob(f"usage-{call or '*'}-*.json")]


def used_minutes(usage: list[dict]) -> float:
    return sum(item.get("minutes", 0) for item in usage)


def spent_dollars(folder: Path) -> float:
    return dollars(used_minutes(read_usage(folder)))


def is_lost(folder: Path, job: Job, call: str) -> bool:
    """Whether a call gave up because its machines were taken away too often."""
    machines = read_usage(folder, call)
    return len(machines) > MACHINES and not is_job_finished(folder, job)


def kill_marked(marker: str) -> list[int]:
    """Kills every process of a step, also those that no longer belong to its first process."""
    wanted, killed = f"{MARKER}={marker}".encode(), []
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit():
            with contextlib.suppress(OSError):
                if wanted in (folder / "environ").read_bytes().split(b"\0"):
                    os.kill(int(folder.name), signal.SIGKILL)
                    killed.append(int(folder.name))
    return killed


def supervise(command: list[str], step: Step, log: Path, minutes: float) -> str | None:
    """Runs a step's process and shows its output. Returns what went wrong, if anything."""
    marker = f"{step.id}-{uuid.uuid4().hex}"
    process = subprocess.Popen(
        command,
        cwd=REPO,
        env=os.environ | {MARKER: marker, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )

    def show() -> None:
        with log.open("w", encoding="utf-8") as file:
            for line in process.stdout:
                print(f"[{step.id}] {line}", end="", flush=True)
                file.write(line)

    reader = threading.Thread(target=show, daemon=True)
    reader.start()
    problem = None
    try:
        code = process.wait(minutes * 60)
        problem = f"exit code {code}" if code else None
    except subprocess.TimeoutExpired:
        problem = f"stopped after {minutes:.0f} minutes"
        process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(STOP_SECONDS)
    finally:
        kill_marked(marker)
        process.wait()
        reader.join(10)
    return problem


def attempt_step(step: Step, where: Where, quick: bool, minutes: float) -> bool:
    """One attempt. Without success, what was measured so far is kept as a partial result.

    Modal interrupts the process shortly before it takes a machine away.
    """
    place = where.work / "step"
    shutil.rmtree(place, ignore_errors=True)
    place.mkdir(parents=True)
    output, raw, log = place / "result.json", place / "raw.json.gz", place / "log.txt"
    command = [sys.executable, str(Path(__file__).resolve()), "--step", step.id]
    command += ["--output", str(output), "--model", where.model, "--engines", str(where.engines)]
    command += ["--data", str(where.data), "--folder", str(where.folder)]
    command += ["--work", str(where.work), *(["--quick"] if quick else [])]
    began = time.monotonic()
    interrupt = None
    try:
        problem = supervise(command, step, log, minutes)
    except KeyboardInterrupt as error:
        problem, interrupt = "the machine was taken away", error
    result = read_json(output)
    if problem is None and not (result or {}).get("complete"):
        problem = "no complete result"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    if result is not None:
        result["minutes"] = (time.monotonic() - began) / 60
        name = f"{step.id}.json" if problem is None else f"{step.id}.partial.json"
        write_json(where.folder / name, result)
    if raw.exists():
        shutil.copyfile(raw, where.folder / f"{step.id}.raw.json.gz")
    (where.folder / f"{step.id}.log").write_text(text, encoding="utf-8")
    if problem is not None:
        with (where.folder / f"{step.id}.errors.txt").open("a", encoding="utf-8") as errors:
            errors.write(f"{problem}\n{text[-4000:]}\n\n")
        print(f"{step.id}: FAILED, {problem}", flush=True)
    if interrupt is not None:
        raise interrupt
    return problem is None


def run_job(
    job: Job,
    where: Where,
    quick: bool = False,
    commit: Callable[[], None] = lambda: None,
    call: str = "",
) -> bool:
    """Runs the unfinished steps of a job. `commit` makes the files visible elsewhere.

    If the machine is taken away, the same `call` starts again on another one. The time limit
    counts the minutes of all its machines, and after too many of them the call gives up.
    """
    where.folder.mkdir(parents=True, exist_ok=True)
    call = call or f"{job.name}-{uuid.uuid4().hex[:8]}"
    earlier = read_usage(where.folder, call)
    usage = where.folder / f"usage-{call}-{uuid.uuid4().hex[:8]}.json"
    began, lock, done = time.monotonic(), threading.Lock(), threading.Event()

    def minutes() -> float:
        return CONTAINER_START_MINUTES + (time.monotonic() - began) / 60

    def save_usage() -> None:
        with lock:
            write_json(usage, {"job": job.name, "minutes": minutes(), "ended": done.is_set()})

    def keep_saving() -> None:
        while not done.wait(SAVE_SECONDS):
            save_usage()

    save_usage()
    commit()
    threading.Thread(target=keep_saving, daemon=True).start()
    try:
        for step in job.steps if len(earlier) < MACHINES else ():
            for _ in range(ATTEMPTS):
                left = job.limit_minutes - used_minutes(earlier) - minutes()
                if is_step_finished(where.folder, step) or left < min(1, step.minutes):
                    break
                attempt_step(step, where, quick, min(step.limit_minutes, left))
                save_usage()
                commit()
        done.set()
    finally:
        save_usage()
        commit()
    return is_job_finished(where.folder, job)


def run_command(step: Step, where: Where, quick: bool) -> dict:
    """An existing script. The reports that it writes are copied to the results."""
    values = QUICK_VALUES if quick else FULL_VALUES
    command = COMMANDS[step.id].format(
        python=sys.executable, model=where.model, engines=where.engines, **values
    )
    began = time.time()
    environment = os.environ | {"CROWDSERVE_WEIGHTS": where.model}
    process = subprocess.Popen(
        ["bash", "-c", command],
        cwd=REPO,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line.rstrip())
    if process.wait() != 0:
        raise SystemExit(f"exit code {process.returncode}")
    new = [path for path in RESULTS_DIR.glob("*") if path.stat().st_mtime >= began - 1]
    reports = where.folder / "reports"
    reports.mkdir(exist_ok=True)
    for path in new:
        shutil.copyfile(path, reports / path.name)
    last = [line for line in lines if line.strip()][-3:]
    return {"command": command, "reports": sorted(path.name for path in new), "last_lines": last}


def measure_step(step: Step, where: Where, quick: bool, output: Path) -> None:
    """The process of one step."""

    def stop(*_) -> None:
        raise SystemExit("the time limit is over")

    signal.signal(signal.SIGTERM, stop)
    from compare_engines import Places, environment

    places = Places(where.engines, where.model, where.work)
    common = {
        "part": step.part,
        "name": step.name,
        "repeat": step.repeat,
        "quick": quick,
        "machine": os.environ.get("MODAL_TASK_ID") or platform.node(),
        "environment": environment(places),
    }

    def save(result: dict, complete: bool = False) -> None:
        write_json(output, common | result | {"complete": complete})

    if step.id in COMMANDS:
        save(run_command(step, where, quick), complete=True)
        return

    from suite_measure import QUICK, Context, Settings, run_step

    from crowdserve.tokenizer import Tokenizer

    def save_raw(rows: object) -> None:
        with gzip.open(output.with_name("raw.json.gz"), "wt", encoding="utf-8") as file:
            json.dump(rows, file)

    tokenizer = Tokenizer(where.model)
    context = Context(
        places=places,
        tokenizer=tokenizer,
        token_range=(1000, tokenizer.tokenizer.vocab_size),
        settings=QUICK if quick else Settings(),
        data=where.data,
        save=save,
        save_raw=save_raw,
    )
    save(run_step(context, step), complete=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--job", help="a part and its repeat, such as load-1")
    chosen.add_argument("--step", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/crowdserve-suite"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    where = Where(
        args.model,
        args.engines.absolute(),
        args.data.absolute(),
        args.folder.absolute(),
        args.work.absolute(),
    )
    jobs = {job.name: job for job in plan(args.quick)}
    if args.step:
        steps = {step.id: step for job in jobs.values() for step in job.steps}
        measure_step(steps[args.step], where, args.quick, args.output)
    elif args.job not in jobs:
        sys.exit(f"unknown job {args.job}; choose from {', '.join(jobs)}")
    elif not run_job(jobs[args.job], where, args.quick):
        sys.exit("some steps failed, see the .errors.txt files")


if __name__ == "__main__":
    main()
