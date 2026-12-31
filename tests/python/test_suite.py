import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from test_benchmark_engine import load

FAKE_STEP = """
import json, os, pathlib, subprocess, sys, time

arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))
step, output = arguments["--step"], pathlib.Path(arguments["--output"])
work = pathlib.Path(arguments["--work"])
with (work / "attempts.txt").open("a") as file:
    file.write(step + "\\n")
attempt = (work / "attempts.txt").read_text().split().count(step)

def save(**values):
    output.write_text(json.dumps({"part": "p", "name": step, **values}))

if step.endswith("fails"):
    sys.exit("broken")
if step.endswith("recovers") and attempt == 1:
    sys.exit("broken once")
if step.endswith("incomplete"):
    save(points=[1], complete=False)
    sys.exit(0)
if step.endswith("hangs"):
    save(points=[1, 2], complete=False)
    child = subprocess.Popen(["sleep", "300"], start_new_session=True)
    (work / "child.txt").write_text(str(child.pid))
    time.sleep(300)
if step.endswith("leaves"):
    child = subprocess.Popen(["sleep", "300"], start_new_session=True)
    (work / "child.txt").write_text(str(child.pid))
save(complete=True)
print("done")
"""


@pytest.fixture(scope="module")
def plans():
    return load("suite_plan")


@pytest.fixture
def suite(tmp_path, monkeypatch):
    module = load("suite")
    script = tmp_path / "fake.py"
    script.write_text(FAKE_STEP)
    monkeypatch.setattr(module, "__file__", str(script))
    monkeypatch.setattr(module, "STOP_SECONDS", 5)
    return module


@pytest.fixture
def where(suite, tmp_path):
    folders = [tmp_path / name for name in ("engines", "data", "folder", "work")]
    folders[2].mkdir()
    return suite.Where("model", *folders)


def job(plans, *names, minutes=5.0):
    return plans.Job("job", tuple(plans.Step("part", name, 1, minutes) for name in names))


def attempts(where):
    return (where.work / "attempts.txt").read_text().split()


def is_running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_plan_covers_every_part_before_it_repeats_one(plans):
    jobs = plans.plan()
    assert len({job.name for job in jobs}) == len(jobs)
    assert [job.steps[0].part for job in jobs[: len(plans.PARTS)]] == list(plans.PARTS)
    repeats = [job.steps[0].repeat for job in jobs]
    assert repeats == sorted(repeats)
    assert [job.steps for job in jobs] == [job.steps for job in plans.plan()]
    orders = {tuple(step.name for step in job.steps) for job in jobs if job.steps[0].part == "load"}
    assert len(orders) > 1


def test_plan_fits_in_the_budget(plans):
    for quick, budget in ((False, plans.BUDGET_DOLLARS), (True, plans.QUICK_BUDGET_DOLLARS)):
        jobs = plans.plan(quick)
        expected = plans.dollars(sum(job.minutes for job in jobs))
        assert expected + max(job.most_dollars for job in jobs) <= budget
        assert f"{expected:.2f}" in plans.estimate(jobs)


def test_quick_plan_is_a_part_of_the_full_one(plans):
    full = {step.id for job in plans.plan() for step in job.steps}
    assert {step.id for job in plans.plan(quick=True) for step in job.steps} <= full


def test_plan_of_some_parts(plans):
    assert {job.steps[0].part for job in plans.plan(only=["crowd", "soak"])} == {"crowd", "soak"}
    with pytest.raises(ValueError, match="unknown part typo"):
        plans.plan(only=["typo"])


def test_every_step_can_be_run(plans):
    suite, measure = load("suite"), load("suite_measure")
    for step in (step for job in plans.plan() for step in job.steps):
        assert (step.id in suite.COMMANDS) != (
            step.name in measure.VARIANTS or step.name == "hugging-face"
        )


def test_jobs_never_exceed_the_budget(plans):
    jobs = [replace(job(plans, "step"), name=str(number)) for number in range(12)]
    most, lock = jobs[0].most_dollars, threading.Lock()
    costs, running, highest = [], set(), []

    def run(item):
        with lock:
            running.add(item.name)
            highest.append(sum(costs) + most * len(running))
        time.sleep(0.01)
        with lock:
            costs.append(most / 2)
            running.remove(item.name)

    budget = 4.1 * most
    finished = set()

    def run_and_finish(item):
        run(item)
        finished.add(item.name)

    problems = plans.run_jobs(
        jobs, run_and_finish, lambda item: item.name in finished, lambda: sum(costs), budget, 3
    )
    assert max(highest) <= budget
    assert len(finished) == 7
    assert len(problems) == 5
    assert all("not started" in problem for problem in problems.values())


def test_jobs_get_a_second_round(plans):
    jobs = [replace(job(plans, "step"), name=name) for name in ("good", "later", "bad", "crash")]
    calls, finished = [], set()

    def run(item):
        calls.append(item.name)
        if item.name == "crash":
            raise ConnectionError("machine lost")
        if item.name == "good" or calls.count(item.name) == 2 and item.name == "later":
            finished.add(item.name)

    problems = plans.run_jobs(jobs, run, lambda item: item.name in finished, lambda: 0.0, 99, 2)
    assert sorted(calls) == ["bad", "bad", "crash", "crash", "good", "later", "later"]
    assert problems == {
        "bad": "some steps failed, see their logs",
        "crash": "ConnectionError: machine lost",
    }


def test_lost_job_waits_and_is_tried_again(plans, monkeypatch):
    monkeypatch.setattr(plans, "PAUSE_SECONDS", 0.3)
    calls, finished = [], set()

    def run(item):
        calls.append((item.name, time.monotonic()))
        if [name for name, _ in calls].count("0") <= 2 and item.name == "0":
            return True
        finished.add(item.name)
        return False

    jobs = [replace(job(plans, "step"), name=str(number)) for number in range(3)]
    assert plans.run_jobs(jobs, run, lambda item: item.name in finished, lambda: 0.0, 99, 1) == {}
    assert [name for name, _ in calls] == ["0", "0", "0", "1", "2"]
    moments = [moment for _, moment in calls]
    assert moments[1] - moments[0] >= 0.3 and moments[2] - moments[1] >= 0.3
    assert moments[4] - moments[2] < 0.3


def test_too_many_losses_end_the_run(plans, monkeypatch):
    monkeypatch.setattr(plans, "PAUSE_SECONDS", 0.01)
    calls = []
    jobs = [replace(job(plans, "step"), name=str(number)) for number in range(5)]

    def lose(item):
        calls.append(item.name)
        return True

    problems = plans.run_jobs(jobs, lose, lambda item: False, lambda: 0.0, 99, 2)
    assert plans.MOST_LOSSES <= len(calls) <= plans.MOST_LOSSES + 1
    assert set(problems.values()) == {"not started, too many machines were taken away"}


def test_failed_steps_do_not_stop_the_others(plans, suite, where):
    commits = []
    steps = job(plans, "fails", "recovers", "incomplete", "works")
    assert not suite.run_job(steps, where, commit=lambda: commits.append(1))
    names = [name.removeprefix("part-1-") for name in attempts(where)]
    assert names == ["fails"] * 2 + ["recovers"] * 2 + ["incomplete"] * 2 + ["works"]
    finished = [suite.is_step_finished(where.folder, step) for step in steps.steps]
    assert finished == [False, True, False, True]
    assert len(commits) == 2 + len(names)
    errors = (where.folder / "part-1-fails.errors.txt").read_text()
    assert errors.count("exit code 1") == 2 and "broken" in errors
    partial = json.loads((where.folder / "part-1-incomplete.partial.json").read_text())
    assert partial["points"] == [1]
    assert "done" in (where.folder / "part-1-works.log").read_text()


def test_finished_steps_are_not_run_again(plans, suite, where):
    suite.run_job(job(plans, "works", "fails"), where)
    assert suite.run_job(job(plans, "works"), where)
    assert attempts(where).count("part-1-works") == 1
    assert suite.spent_dollars(where.folder) == pytest.approx(
        2 * plans.dollars(plans.CONTAINER_START_MINUTES), rel=0.1
    )


def test_damaged_result_is_run_again(plans, suite, where):
    (where.folder / "part-1-works.json").write_text('{"complete": tr')
    assert suite.run_job(job(plans, "works"), where)


def test_step_that_hangs_is_stopped_with_all_its_processes(plans, suite, where):
    (step,) = job(plans, "hangs").steps
    began = time.monotonic()
    assert not suite.attempt_step(step, where, quick=False, minutes=2 / 60)
    assert time.monotonic() - began < 15
    assert not is_running(int((where.work / "child.txt").read_text()))
    assert "stopped after" in (where.folder / f"{step.id}.errors.txt").read_text()
    partial = json.loads((where.folder / f"{step.id}.partial.json").read_text())
    assert partial["points"] == [1, 2]


def test_processes_left_behind_are_stopped(plans, suite, where):
    (step,) = job(plans, "leaves").steps
    assert suite.attempt_step(step, where, quick=False, minutes=1)
    assert not is_running(int((where.work / "child.txt").read_text()))


def test_job_stops_at_its_time_limit(plans, suite, where, monkeypatch):
    monkeypatch.setattr(suite, "CONTAINER_START_MINUTES", 1000)
    assert not suite.run_job(job(plans, "works"), where)
    assert not (where.work / "attempts.txt").exists()


def test_time_on_lost_machines_counts(plans, suite, where):
    steps = job(plans, "works")

    def machine(call, number, minutes):
        usage = {"job": "job", "minutes": minutes, "ended": False}
        suite.write_json(where.folder / f"usage-{call}-{number}.json", usage)

    machine("job-a", 1, steps.limit_minutes)
    assert not suite.run_job(steps, where, call="job-a")
    assert not (where.work / "attempts.txt").exists()
    assert not suite.is_lost(where.folder, steps, "job-a")
    assert suite.spent_dollars(where.folder) == pytest.approx(
        plans.dollars(steps.limit_minutes + plans.CONTAINER_START_MINUTES), rel=0.1
    )
    for number in range(suite.MACHINES):
        machine("job-b", number, 1)
    assert not suite.run_job(steps, where, call="job-b")
    assert suite.is_lost(where.folder, steps, "job-b")
    assert not (where.work / "attempts.txt").exists()
    assert suite.run_job(steps, where, call="job-c")
    assert not suite.is_lost(where.folder, steps, "job-b")


def test_machine_that_is_taken_away(plans, suite, where, monkeypatch):
    monkeypatch.setattr(suite, "SAVE_SECONDS", 0.2)
    steps, commits = job(plans, "works", "hangs"), []

    def interrupt():
        while not (where.work / "child.txt").exists():
            time.sleep(0.05)
        time.sleep(1.5)
        signal.raise_signal(signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        suite.run_job(steps, where, commit=lambda: commits.append(1), call="job-a")
    assert not is_running(int((where.work / "child.txt").read_text()))
    (usage,) = suite.read_usage(where.folder, "job-a")
    assert not usage["ended"] and usage["minutes"] > plans.CONTAINER_START_MINUTES
    assert suite.is_step_finished(where.folder, steps.steps[0])
    hangs = steps.steps[1].id
    assert "taken away" in (where.folder / f"{hangs}.errors.txt").read_text()
    assert json.loads((where.folder / f"{hangs}.partial.json").read_text())["points"] == [1, 2]
    assert len(commits) == 3


def test_script_step_keeps_its_reports(suite, plans, where, tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    (results / "old.md").write_text("old")
    os.utime(results / "old.md", (0, 0))
    (step,) = job(plans, "script").steps
    command = f"echo $CROWDSERVE_WEIGHTS; echo new > {results}/new.md"
    monkeypatch.setattr(suite, "RESULTS_DIR", results)
    monkeypatch.setattr(suite, "COMMANDS", {step.id: command})
    result = suite.run_command(step, where, quick=True)
    assert (result["reports"], result["last_lines"]) == (["new.md"], ["model"])
    assert (where.folder / "reports" / "new.md").read_text() == "new\n"
    monkeypatch.setattr(suite, "COMMANDS", {step.id: "exit 3"})
    with pytest.raises(SystemExit, match="exit code 3"):
        suite.run_command(step, where, quick=True)


def test_plan_needs_no_other_package():
    folder = os.path.dirname(load("suite_plan").__file__)
    command = [sys.executable, "-S", "suite_plan.py", "--quick"]
    assert b"Total" in subprocess.run(command, check=True, cwd=folder, capture_output=True).stdout
