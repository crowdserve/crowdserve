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


@pytest.fixture
def results():
    http = []
    for engine, speed in (("vllm", 300), ("servellm", 200), ("sglang", 310)):
        points = [
            {
                "name": name,
                "clients": clients,
                "summary": {"output_tokens_per_second": {"median": speed * clients, "p90": 0}},
            }
            for name, clients in (("sweep", 1), ("sweep", 8), ("shared", 32))
        ]
        http.append({"engine": engine, "points": points})
    return {
        "http": http,
        "startup_kept": startup_entries({"sglang": 37, "vllm": 43, "servellm": 8}),
        "startup_deleted": startup_entries({"servellm": 9, "vllm": 158, "sglang": 101}),
    }


def write(folder, name, content, errors=()):
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"errors": list(errors)} | content))
    return path


def test_values_come_from_the_right_rows(script, results):
    assert script.speeds(results) == {
        "servellm": {1: 200, 8: 1600},
        "vllm": {1: 300, 8: 2400},
        "sglang": {1: 310, 8: 2480},
    }
    kept = script.start_seconds(results, "startup_kept")
    assert list(kept.items()) == [("servellm", 8), ("vllm", 43), ("sglang", 37)]


def test_files_are_joined_and_checked(script, results, tmp_path):
    files = [write(tmp_path, part, {part: value}) for part, value in results.items()]
    assert script.load(files) == results
    with pytest.raises(ValueError, match="no results for http"):
        script.load(files[1:])
    with pytest.raises(ValueError, match="more than one file"):
        script.load([*files, files[0]])
    with pytest.raises(ValueError, match="run with errors"):
        script.load([write(tmp_path, "failed", results, ["vllm"])])


def test_charts_are_the_same_every_time(script, results, tmp_path):
    pytest.importorskip("matplotlib")
    file = write(tmp_path, "all", results)
    script.main([str(file), "--output", str(tmp_path / "one")])
    script.main([str(file), "--output", str(tmp_path / "two")])
    for name in ("speed.svg", "startup.svg"):
        first = (tmp_path / "one" / name).read_bytes()
        assert first.startswith(b"<?xml")
        assert first == (tmp_path / "two" / name).read_bytes()
