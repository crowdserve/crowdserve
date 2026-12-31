import json
import subprocess
from pathlib import Path

import pytest
from test_benchmark_engine import load, small_options
from test_benchmark_multi_turn import ChatTokenizer

import crowdserve.tokenizer


@pytest.fixture(scope="module")
def script():
    return load("benchmark_change")


def points(tpot, ttft=0.1, speed=100.0, clients=(8, 32)):
    run = {
        "tpot_p50_seconds": tpot,
        "ttft_p50_seconds": ttft,
        "output_tokens_per_second": speed,
    }
    return [{"attention": "triton", "concurrency": c, "runs": [run, run]} for c in clients]


@pytest.mark.parametrize(
    ("after", "keep"),
    [
        (points(0.0095), True),
        (points(0.0096), False),
        (points(0.008, ttft=0.106), False),
        (points(0.008, speed=94.0), False),
        (points(0.008, ttft=0.104, speed=96.0), True),
        (points(0.0106, clients=(8,)) + points(0.008, clients=(32,)), False),
    ],
)
def test_rule(script, after, keep):
    before, after = script.combine([points(0.01)] * 2), script.combine([after] * 2)
    assert len(before[0]["runs"]) == 4
    assert script.verdict(script.relative_changes(before, after))["keep"] is keep


def test_version_is_measured_in_its_own_process(script, tmp_path, monkeypatch):
    commands = []

    def fake_run(command, env, check):
        commands.append((command, env["PYTHONPATH"], check))
        Path(command[-1]).write_text("[1]")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert script.run_version(tmp_path, ["--model", "m"]) == [1]
    ((command, python_path, check),) = commands
    assert (python_path, check) == (str(tmp_path), True)
    assert command[2:6] == ["--model", "m", "--version", str(tmp_path)]


def test_wrong_version_is_refused(script, tmp_path):
    script.check_version(Path(crowdserve.__file__).parents[1])
    with pytest.raises(RuntimeError, match="editable install"):
        script.check_version(tmp_path)


def test_command(script, tiny_checkpoint, tmp_path, monkeypatch):
    engine_script = load("benchmark_engine")
    monkeypatch.setattr(crowdserve.tokenizer, "Tokenizer", ChatTokenizer)
    small = small_options(engine_script, concurrency=(1, 32), requests_per_client=1)
    monkeypatch.setattr(script, "DEFAULTS", small)
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path / "results")
    original = engine_script.LLMEngine
    monkeypatch.setattr(
        engine_script,
        "LLMEngine",
        lambda config, model: original(config, model=model, tokenizer=ChatTokenizer()),
    )
    seen = []

    def run_here(folder, arguments):
        seen.append((folder.name, arguments[arguments.index("--seed") + 1]))
        output = tmp_path / "points.json"
        installed = str(Path(crowdserve.__file__).parents[1])
        script.main([*arguments, "--version", installed, "--measure", str(output)])
        return json.loads(output.read_text())

    monkeypatch.setattr(script, "run_version", run_here)
    command = f"--model {tiny_checkpoint} --device cpu --num-blocks 256 --warmup-runs 0 --runs 1"
    folders = ["--before", "old", "--after", "new", "--before-commit", "abc1234"]
    script.main([*command.split(), *folders])

    assert seen == [("old", "0"), ("new", "0"), ("new", "100"), ("old", "100")]
    (data,) = (tmp_path / "results").glob("*-change.json")
    results = json.loads(data.read_text())
    assert [len(point["runs"]) for point in results["before"] + results["after"]] == [2] * 4
    text = data.with_suffix(".md").read_text()
    assert "Before: `abc1234`" in text
    assert "Keep the change: **" in text
    assert str(tiny_checkpoint) not in data.read_text() + text


def test_both_versions_are_required(script):
    with pytest.raises(SystemExit):
        script.main(["--model", "m", "--before", "old"])
