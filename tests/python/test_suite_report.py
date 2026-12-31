import json

import pytest
from test_benchmark_engine import load


@pytest.fixture(scope="module")
def script():
    return load("suite_report")


@pytest.fixture(scope="module")
def plans():
    return load("suite_plan")


ENVIRONMENT = {
    "commit": "abc1234",
    "date": "2027-01-01",
    "gpu": "Some GPU",
    "driver": "1.0",
    "cpu": "Some CPU",
    "cpu_count": 8,
    "versions": {"vllm": {"vllm": "0.36.0"}},
}


def spread(value):
    return dict.fromkeys(("mean", "p50", "p90", "p95", "p99", "max"), value)


def measured(value=1.0, **changes):
    return {
        "requests": 10,
        "failed_requests": 0,
        "requests_per_second": value,
        "output_tokens": 1000,
        "output_tokens_per_second": 1000 * value,
        "seconds": value,
        "first_token_seconds": spread(value / 10),
        "seconds_per_token": spread(value / 100),
        "gap_seconds": spread(value / 100),
        "reply_seconds": spread(value),
        "share_within_limits": {"interactive": 1.0, "relaxed": 1.0},
        "watts": 100,
        "gpu_memory_mib": 20000,
    } | changes


def workload(clients=64, **changes):
    return {"clients": clients, "prompt_tokens": 512, "shared_tokens": 0} | changes


def write(folder, part, name, repeat=1, partial=False, **values):
    result = {"part": part, "name": name, "repeat": repeat, "quick": False, "machine": "m1"}
    result |= {"environment": ENVIRONMENT, "complete": not partial} | values
    ending = ".partial.json" if partial else ".json"
    (folder / f"{part}-{repeat}-{name}{ending}").write_text(json.dumps(result))


def lines_with(text, *parts):
    return [line for line in text.splitlines() if all(part in line for part in parts)]


def test_wilson(script):
    assert script.wilson(50, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    low, high = script.wilson(0, 64)
    assert low == pytest.approx(0, abs=1e-9)
    assert high == pytest.approx(0.0566, abs=1e-4)


def test_paired_answers(script):
    ours = [True] * 6 + [False] * 1 + [True] * 40 + [False] * 53 + [None]
    theirs = [False] * 6 + [True] * 1 + [True] * 40 + [False] * 53 + [True]
    found = script.compare_answers(ours, theirs)
    assert (found["questions"], found["only_ours"], found["only_theirs"]) == (100, 6, 1)
    assert found["difference"] == pytest.approx(0.05)
    assert found["p"] == pytest.approx(0.125)
    assert (found["low"], found["high"]) == pytest.approx((-0.0009, 0.1009), abs=1e-3)
    same = script.compare_answers([True, False], [True, False])
    assert (same["p"], same["low"], same["high"]) == (1.0, 0, 0)


def test_highest_rate_ends_at_the_first_miss(script):
    shares = [(2, 1.0), (4, 0.95), (6, 0.85), (8, 0.92)]
    result = {
        "points": [
            {"rate": rate, "share_within_limits": {"interactive": share}} for rate, share in shares
        ]
    }
    assert script.highest_rate(result, "interactive", 0.90) == 4
    assert script.highest_rate(result, "interactive", 0.99) == 2
    assert script.highest_rate({"points": result["points"][2:]}, "interactive", 0.90) == 0


def test_cells(script):
    assert script.cell([0.3, 0.1, 0.2], 1000) == "200 (100 to 300)"
    assert script.cell([1234.5]) == "1,234"
    assert script.cell([None, 2.0], 1, 1) == "2.0"
    assert script.cell([None]) == script.cell([]) == "not measured"


def test_report_of_a_run_that_stopped_early(script, plans, tmp_path):
    for repeat, value in ((1, 1.0), (2, 2.0), (3, 4.0)):
        points = [workload() | measured(value)]
        write(tmp_path, "load", "vllm", repeat, points=points, start_seconds=40.0)
    write(tmp_path, "load", "crowdserve", partial=True, points=[workload() | measured(3.0)])
    write(tmp_path, "load", "sglang", partial=True, points=[workload() | measured(9.0)])
    write(tmp_path, "load", "sglang", points=[workload() | measured(5.0, failed_requests=2)])
    (tmp_path / "load-1-hugging-face.json").write_text('{"part": "load"')
    text = script.report(tmp_path, plans.plan(only=["load"]))

    row = "| 64 clients, 512 tokens | vLLM | 2,000 (1,000 to 4,000) | 2.00 (1.00 to 4.00) | 200 "
    assert lines_with(text, row)
    assert lines_with(text, "| 64 clients, 512 tokens | CrowdServe | 3,000 |")
    assert lines_with(text, "| 64 clients, 512 tokens | SGLang | 5,000 |")
    assert "- Finished: 4 of 12 steps" in text
    assert lines_with(text, "NOT finished: `load-1-crowdserve`, partial result used")
    assert lines_with(text, "NOT finished: `load-1-hugging-face`")
    assert "- Failed requests: 2 (load, sglang)" in text
    assert "Some GPU" in text and "Could not be written" not in text
    (cost,) = lines_with(text, "| vLLM | 40.0 (40.0 to 40.0) |")
    assert "| 200 (100 to 400) |" in cost


def test_report_of_nothing(script, plans, tmp_path):
    text = script.report(tmp_path, plans.plan())
    assert "- Finished: 0 of" in text
    assert "Could not be written" not in text


def test_section_that_fails_does_not_cost_the_report(script, plans, tmp_path):
    write(tmp_path, "traffic", "vllm", points=[{"rate": 2}])
    write(tmp_path, "load", "vllm", points=[workload() | measured()])
    text = script.report(tmp_path, plans.plan())
    assert len(lines_with(text, "Could not be written")) == 1
    assert lines_with(text, "64 clients", "vLLM")


def test_traffic_and_script_sections(script, plans, tmp_path):
    points = [{"rate": rate} | measured(rate / 10) for rate in (2, 4)]
    points[1]["share_within_limits"] = {"interactive": 0.5, "relaxed": 0.95}
    write(tmp_path, "traffic", "vllm", points=points)
    write(tmp_path, "router", "all", last_lines=["a | b", "done"], reports=["r.md", "r.json"])
    text = script.report(tmp_path, plans.plan())
    assert "| vLLM | 2 | 2 | 4 | 2 |" in text
    assert "| 4 | vLLM | 50 | 95 | 40 | 40 | 4.0 | 4.0 |" in text
    assert "| router, all | a / b<br>done |" in text
    assert "- `r.md`" in text and "`r.json`" not in text


@pytest.mark.parametrize(("change", "good"), [(1.01, True), (1.03, False), (0.95, True)])
def test_rule_for_shared_replies(script, tmp_path, change, good):
    for repeat in (1, 2, 3):
        base = workload(32) | measured(repeat)
        write(tmp_path, "switches", "crowdserve", repeat, points=[base])
        other = workload(32) | measured(repeat * change)
        write(tmp_path, "switches", "crowdserve-sharing", repeat, points=[other])
    (line,) = script.verdicts(script.read_results(tmp_path))
    assert ("may NOT" not in line) == good
    assert f"{(change - 1) * 100:+.1f}%" in line


@pytest.mark.parametrize(
    ("ours", "theirs", "words"),
    [
        ([True] * 500 + [False] * 500, [True] * 500 + [False] * 500, "is as good as"),
        ([True] * 450 + [False] * 550, [True] * 500 + [False] * 500, "NOT shown"),
        ([True, False] * 20, [False, True] * 20, "NOT shown"),
        ([False] * 1000, [False] * 1000, "no verdict"),
    ],
)
def test_rule_for_quality(script, tmp_path, ours, theirs, words):
    write(tmp_path, "quality", "crowdserve", correct=ours, texts=["a"] * len(ours))
    write(tmp_path, "quality", "hugging-face", correct=theirs, texts=["a"] * len(theirs))
    results = script.read_results(tmp_path)
    (line,) = script.verdicts(results)
    assert words in line
    assert "100%" in lines_with("\n".join(script.quality_section(results)), "CrowdServe")[0]


def test_rule_for_the_crowd(script, tmp_path):
    seconds = {
        "crowdserve": (5.0, 8.0),
        "crowdserve-sharing": (1.0, 7.0),
        "vllm": (1.5, 4.0),
        "sglang": (3.0, 5.0),
    }
    for name, values in seconds.items():
        points = [
            {"questions": questions, "spread_seconds": 0.0, "runs": [measured(value)] * 3}
            for questions, value in zip((1, 256), values, strict=True)
        ]
        write(tmp_path, "crowd", name, points=points)
    results = script.read_results(tmp_path)
    (line,) = script.verdicts(results)
    assert "is done first: 1; with which another engine is: 256." in line
    assert "| 256 | 8.00 | 7.00 | 4.00 | 5.00 |" in "\n".join(script.crowd_section(results))


def test_rule_for_merging(script, tmp_path):
    seconds = {
        ("crowdserve-sharing", "direct"): [(1.0, 2.0, 2.0), (1.1, 2.1, 2.0), (1.0, 2.0, 2.0)],
        ("crowdserve", "proxy"): [(1.05, 3.0, 1.0), (1.0, 3.1, 1.1), (1.0, 2.05, 1.0)],
        ("vllm", "proxy"): [(2.0, 3.0, 1.0)] * 3,
    }
    kinds = [(1, 0.0, False), (20, 1.0, False), (1, 0.0, True)]
    for (name, way), repeats in seconds.items():
        for repeat, values in enumerate(repeats, 1):
            points = [
                dict(zip(("questions", "spread_seconds", "own_limits"), kind, strict=True))
                | {"way": way, "runs": [measured(value)]}
                for kind, value in zip(kinds, values, strict=True)
            ]
            write(tmp_path, "merging", name, repeat, points=points)
    results = script.read_results(tmp_path)
    same_engine, vllm = script.verdicts(results)
    assert "level: 1 / 20, within 1 s; slower: 1, own limits." in same_engine
    assert "faster: 1 / 20, within 1 s; slower: 1, own limits." in vllm
    text = "\n".join(script.merging_section(results))
    assert (
        "| 1, own limits | 1.00 (1.00 to 1.10) | 2.00 (2.00 to 2.00) | 1.00 (1.00 to 1.00) |"
        in text
    )


@pytest.mark.parametrize(
    ("blocks", "failed", "word"), [(0, 0, "passed"), (3, 0, "FAILED"), (0, 1, "FAILED")]
)
def test_rule_for_the_soak(script, tmp_path, blocks, failed, word):
    stats = {"num_running": 0, "num_waiting": 0, "active_blocks": blocks}
    values = measured(failed_requests=failed) | {"stats_after": stats, "leaving_clients": 3}
    values |= {"memory_mib_before": 700.0, "memory_mib_after": 710.0}
    write(tmp_path, "soak", "crowdserve", **values, first_third=measured(), last_third=measured())
    results = script.read_results(tmp_path)
    assert word in script.verdicts(results)[0]
    assert f"| Blocks still in use afterwards | {blocks} |" in script.soak_section(results)


def test_files(script, tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"quick": True, "only": ["quality"]}))
    write(tmp_path, "quality", "vllm", correct=[True], texts=["long text"], points=[])
    text, data = script.write_report(tmp_path)
    assert "- Finished: 1 of 4 steps" in text.read_text()
    (result,) = json.loads(data.read_text())
    assert result["correct"] == [True] and "texts" not in result
    script.write_report(tmp_path)
    assert len(json.loads(data.read_text())) == 1
