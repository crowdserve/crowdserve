"""What the full benchmark suite runs, and what that costs on Modal.

python benchmarks/suite_plan.py
python benchmarks/suite_plan.py --quick
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

DOLLARS_PER_HOUR = 1.75
CONTAINER_START_MINUTES = 2
BUDGET_DOLLARS = 24.0
QUICK_BUDGET_DOLLARS = 5.0
ROUNDS = 2
PAUSE_SECONDS = 20 * 60
MOST_LOSSES = 12


@dataclass(frozen=True)
class Part:
    """`steps` are the expected minutes of each step, `quick` those of a quick run."""

    steps: dict[str, float]
    quick: dict[str, float]
    repeats: int = 1


ENGINES = {"crowdserve": 1.0, "vllm": 4.0, "sglang": 3.0}
PARTS = {
    "tests": Part({"gpu": 3, "python": 6, "cpp": 1}, {"gpu": 3, "python": 6, "cpp": 1}),
    "load": Part(
        {"crowdserve": 8, "vllm": 8.5, "sglang": 7.5, "hugging-face": 3},
        ENGINES | {"hugging-face": 1},
        repeats=3,
    ),
    "quality": Part(
        {"crowdserve": 3, "vllm": 4.5, "sglang": 4, "hugging-face": 7},
        ENGINES | {"hugging-face": 1},
    ),
    "crowd": Part(
        {"crowdserve": 4, "crowdserve-sharing": 3, "vllm": 5, "sglang": 4.5},
        ENGINES | {"crowdserve-sharing": 1},
        repeats=3,
    ),
    "merging": Part(
        {"crowdserve": 6.5, "crowdserve-sharing": 2.5, "vllm": 6.5, "sglang": 6.5},
        {"crowdserve": 1, "crowdserve-sharing": 1, "vllm": 4},
        repeats=3,
    ),
    "traffic": Part({"crowdserve": 13, "vllm": 15, "sglang": 14}, ENGINES, repeats=3),
    "switches": Part(
        dict.fromkeys(
            (
                "crowdserve",
                "crowdserve-no-graphs",
                "crowdserve-no-prefix-cache",
                "crowdserve-sharing",
                "crowdserve-reply-cache",
            ),
            2.2,
        ),
        {"crowdserve": 1, "crowdserve-no-graphs": 1, "crowdserve-reply-cache": 1},
        repeats=3,
    ),
    "equal-limits": Part(
        {"crowdserve-256": 3, "vllm-64": 5, "sglang-64": 4},
        {"crowdserve-256": 1, "vllm-64": 2, "sglang-64": 2},
        repeats=3,
    ),
    "soak": Part({"crowdserve": 17}, {"crowdserve": 2}),
    "in-process": Part({"all": 8}, {"all": 5}),
    "startup-kept": Part({"all": 18}, {"all": 12}),
    "startup-deleted": Part({"all": 36}, {}),
    "engine": Part({"decode-step": 4, "mixed-prefix-runtime": 12}, {"decode-step": 3}),
    "multi-turn": Part({"all": 14}, {"all": 5}),
    "router": Part({"all": 27}, {"all": 6}),
}


@dataclass(frozen=True)
class Step:
    part: str
    name: str
    repeat: int
    minutes: float

    @property
    def id(self) -> str:
        return f"{self.part}-{self.repeat}-{self.name}"

    @property
    def limit_minutes(self) -> float:
        return 3 * self.minutes + 15


@dataclass(frozen=True)
class Job:
    """The steps that run one after another on the same machine."""

    name: str
    steps: tuple[Step, ...]

    @property
    def minutes(self) -> float:
        return CONTAINER_START_MINUTES + sum(step.minutes for step in self.steps)

    @property
    def limit_minutes(self) -> float:
        return 2 * self.minutes + 20

    @property
    def most_dollars(self) -> float:
        return dollars(self.limit_minutes)


def dollars(minutes: float) -> float:
    return minutes / 60 * DOLLARS_PER_HOUR


def plan(quick: bool = False, only: Iterable[str] = ()) -> list[Job]:
    """First one repeat of every part, then the others: stopping early costs repeats, not parts.

    Within a job the order of the steps is random, but the same each time.
    """
    unknown = set(only) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown part {', '.join(sorted(unknown))}; choose from {list(PARTS)}")
    chosen = {name: part for name, part in PARTS.items() if not only or name in only}
    jobs = []
    for repeat in range(1, 1 + (1 if quick else max(part.repeats for part in PARTS.values()))):
        for name, part in chosen.items():
            minutes = part.quick if quick else part.steps
            if repeat > part.repeats or not minutes:
                continue
            steps = [Step(name, step, repeat, minutes[step]) for step in minutes]
            random.Random(f"{name} {repeat}").shuffle(steps)
            jobs.append(Job(f"{name}-{repeat}", tuple(steps)))
    return jobs


def run_jobs(
    jobs: list[Job],
    run: Callable[[Job], bool],
    is_finished: Callable[[Job], bool],
    spent: Callable[[], float],
    budget: float,
    containers: int,
) -> dict[str, str]:
    """Runs unfinished jobs, a second time if needed, and returns why each remaining one is not.

    A job starts only if the money spent, the most that the running jobs can still cost, and the
    most that this job can cost fit in the budget together. Otherwise it waits for running jobs.
    `run` returns True if the job stopped because its machines were taken away too often. Then no
    job starts for a while, and this one is tried again. After too many losses nothing starts.
    """
    changed = threading.Condition()
    running: dict[str, float] = {}
    problems: dict[str, str] = {}
    losses, pause_end = 0, 0.0

    def fits(job: Job) -> bool:
        return spent() + sum(running.values()) + job.most_dollars <= budget

    def start(job: Job) -> str | None:
        """Waits until the job may start. Returns the reason if it may not."""
        with changed:
            while True:
                pause = pause_end - time.monotonic()
                if losses >= MOST_LOSSES:
                    return "not started, too many machines were taken away"
                if pause > 0:
                    changed.wait(pause)
                elif fits(job):
                    running[job.name] = job.most_dollars
                    return None
                elif running:
                    changed.wait()
                else:
                    return f"not started, it could exceed the budget of ${budget:.0f}"

    def work(job: Job) -> None:
        nonlocal losses, pause_end
        lost = True
        while lost:
            lost = False
            if reason := start(job):
                problems[job.name] = reason
                return
            try:
                lost = run(job)
                problems[job.name] = "some steps failed, see their logs"
            except Exception as error:  # noqa: BLE001
                problems[job.name] = f"{type(error).__name__}: {error}"
            finally:
                with changed:
                    del running[job.name]
                    if lost:
                        losses += 1
                        pause_end = time.monotonic() + PAUSE_SECONDS
                    changed.notify_all()

    for _ in range(ROUNDS):
        with ThreadPoolExecutor(containers) as pool:
            list(pool.map(work, [job for job in jobs if not is_finished(job)]))
    return {job.name: problems[job.name] for job in jobs if not is_finished(job)}


def estimate(jobs: list[Job]) -> str:
    lines = [f"{'Part':<18}{'Runs':>5}{'Minutes each':>14}{'Minutes':>9}{'Dollars':>9}"]
    parts = {}
    for job in jobs:
        parts.setdefault(job.steps[0].part, []).append(job)
    for part, repeats in parts.items():
        minutes = sum(job.minutes for job in repeats)
        lines.append(
            f"{part:<18}{len(repeats):>5}{repeats[0].minutes:>14.0f}{minutes:>9.0f}"
            f"{dollars(minutes):>9.2f}"
        )
    minutes = sum(job.minutes for job in jobs)
    lines.append(f"{'Total':<18}{len(jobs):>5}{'':>14}{minutes:>9.0f}{dollars(minutes):>9.2f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args(argv)
    budget = QUICK_BUDGET_DOLLARS if args.quick else BUDGET_DOLLARS
    print(estimate(plan(args.quick, args.only)))
    print(f"\nA container costs about ${DOLLARS_PER_HOUR} per hour (A10, 8 cores, 32 GiB).")
    print(f"No job starts that could bring the total above ${budget:.0f}.")


if __name__ == "__main__":
    main()
