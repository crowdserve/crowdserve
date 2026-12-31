import json

import pytest
from test_benchmark_engine import load


@pytest.fixture(scope="module")
def script():
    return load("plot_comparison")


def startup_entries(seconds):
    entries = []
    for engine, value in seconds.items():
        for settings, extra in (("fast start", -1), ("default", 0)):
            summary = {"seconds": {"median": value + extra, "p90": 0}}
            entries.append({"engine": engine, "settings": settings, "summary": summary})
    return entries


def load_point(clients, speed, prompt_tokens=512, shared_tokens=0):
    return {
        "clients": clients,
        "prompt_tokens": prompt_tokens,
        "shared_tokens": shared_tokens,
        "output_tokens_per_second": speed,
    }


def crowd_point(questions, seconds, spread=0.0):
    runs = [{"seconds": value} for value in seconds]
    return {"questions": questions, "spread_seconds": spread, "runs": runs}


def step(part, name, points):
    return {"part": part, "name": name, "quick": False, "complete": True, "points": points}


@pytest.fixture
def results():
    suite = []
    for engine, speed in (
        ("vllm", 300),
        ("crowdserve", 200),
        ("sglang", 310),
        ("hugging-face", 50),
    ):
        for change in (-1, 0, 5):
            points = [load_point(clients, clients * speed + change) for clients in (1, 8)]
            points += [load_point(32, 9, prompt_tokens=128), load_point(32, 9, 64, 1024)]
            suite.append(step("load", engine, points))
    for name, seconds in (("vllm", 2), ("crowdserve", 5), ("crowdserve-sharing", 1), ("sglang", 3)):
        points = [
            crowd_point(1, (seconds, seconds, 9)),
            crowd_point(256, (8, 8)),
            crowd_point(1, (9,), 1.0),
        ]
        suite.append(step("crowd", name, points))
    return {
        "suite": suite,
        "startup_kept": startup_entries({"sglang": 37, "vllm": 43, "crowdserve": 8}),
        "startup_deleted": startup_entries({"crowdserve": 9, "vllm": 158, "sglang": 101}),
    }


def write(folder, name, content, errors=()):
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"errors": list(errors)} | content))
    return path


def write_all(folder, results):
    suite = folder / "suite.json"
    suite.write_text(json.dumps(results["suite"]))
    parts = ("startup_kept", "startup_deleted")
    return [suite, *(write(folder, part, {part: results[part]}) for part in parts)]


def test_values_come_from_the_right_rows(script, results):
    assert script.speeds(results["suite"]) == {
        "crowdserve": {1: 200, 8: 1600},
        "vllm": {1: 300, 8: 2400},
        "sglang": {1: 310, 8: 2480},
        "hugging-face": {1: 50, 8: 400},
    }
    kept = script.start_seconds(results, "startup_kept")
    assert list(kept.items()) == [("crowdserve", 8), ("vllm", 43), ("sglang", 37)]


@pytest.mark.parametrize("before", [False, True])
def test_crowd_lines_before_and_after_the_new_default(script, results, before):
    if before:
        old = {"crowdserve": "crowdserve-no-sharing", "crowdserve-sharing": "crowdserve"}
        for result in results["suite"]:
            if result["part"] == "crowd":
                result["name"] = old.get(result["name"], result["name"])
    assert script.crowd_seconds(results["suite"]) == {
        "default": {1: 5, 256: 8},
        "sglang": {1: 3, 256: 8},
        "vllm": {1: 2, 256: 8},
        "sharing": {1: 1, 256: 8},
    }


def test_files_are_joined_and_checked(script, results, tmp_path):
    files = write_all(tmp_path, results)
    assert script.load(files) == results
    with pytest.raises(ValueError, match="no results for suite"):
        script.load(files[1:])
    with pytest.raises(ValueError, match="more than one file"):
        script.load([*files, files[0]])
    with pytest.raises(ValueError, match="run with errors"):
        script.load([write(tmp_path, "failed", results, ["vllm"])])
    for change in ({"quick": True}, {"complete": False}):
        suite = [*results["suite"], results["suite"][0] | change]
        with pytest.raises(ValueError, match="quick run, or has unfinished"):
            script.load(write_all(tmp_path, results | {"suite": suite}))


def test_charts_are_the_same_every_time(script, results, tmp_path):
    pytest.importorskip("matplotlib")
    files = [str(file) for file in write_all(tmp_path, results)]
    script.main([*files, "--output", str(tmp_path / "one")])
    script.main([*files, "--output", str(tmp_path / "two")])
    for name in ("speed.svg", "crowd.svg", "startup.svg"):
        first = (tmp_path / "one" / name).read_bytes()
        assert first.startswith(b"<?xml")
        assert first == (tmp_path / "two" / name).read_bytes()
