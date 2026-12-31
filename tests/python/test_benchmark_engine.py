import gc
import json
import random
import sys
import weakref
from pathlib import Path

import pytest
from test_benchmark_multi_turn import ChatTokenizer
from test_decode_graphs import use_stand_in_graphs
from test_engine import make_engine

import crowdserve.engine as engine_module
import crowdserve.tokenizer
from crowdserve.config import EngineConfig
from crowdserve.engine import LLMEngine
from crowdserve.model.loader import load_model

TOKENS = (1000, 3000)


def load(name):
    sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
    try:
        return __import__(name)
    finally:
        sys.path.pop(0)


@pytest.fixture(scope="module")
def script():
    return load("benchmark_engine")


def small_options(script, **changes):
    values = {"warmup_runs": 0, "runs": 1, "concurrency": (1, 3), "requests_per_client": 2}
    values |= {"prompt_tokens": 40, "output_tokens": 6, "mixed_concurrency": 2}
    values |= {"long_prompt_tokens": 90, "prefix_tokens": 64, "own_tokens": 8}
    values |= {"prefix_output_tokens": 3, "prefix_requests": 4, "pressure_requests": 12}
    values |= {"pressure_blocks": 11, "concurrent_requests": 3}
    return script.Options(**(values | changes))


@pytest.fixture
def make(script, tiny_checkpoint, monkeypatch):
    config = EngineConfig(model_path=str(tiny_checkpoint), device="cpu", num_blocks=256)
    monkeypatch.setattr(crowdserve.tokenizer, "Tokenizer", ChatTokenizer)
    return script.engine_maker(config, load_model(config))


def test_clients_send_one_request_after_another(script, tiny_checkpoint):
    engine = make_engine(tiny_checkpoint, max_num_seqs=8)
    new_prompt = script.prompt_maker(ChatTokenizer(), random.Random(0), TOKENS)
    clients = [[new_prompt(20) for _ in range(3)] for _ in range(2)]
    run = script.run_clients(engine, clients, 5)

    assert [len(record.outputs) for record in run.records] == [5] * 6
    assert run.counters["prefix_cache_queries"] == 6
    for time_index in range(1, len(run.records)):
        now = run.records[time_index].submitted
        unfinished = [r for r in run.records if r.submitted <= now <= r.outputs[-1]]
        assert len(unfinished) <= 2


def test_metrics(script):
    records = [
        script.Record(10, 0.0, [1.0, 1.5, 3.0]),
        script.Record(10, 1.0, [4.0, 5.0, 6.0]),
    ]
    counters = dict.fromkeys(script.COUNTERS, 0)
    counters |= {"prefix_cache_queries": 4, "prefix_cache_hits": 1}
    result = script.measure(script.ClientsRun(records, counters, 7))
    assert result["ttft_p50_seconds"] == 2
    assert result["ttft_p90_seconds"] == 3
    assert result["tpot_p50_seconds"] == 1
    assert result["token_gap_p50_seconds"] == 1
    assert result["token_gap_p99_seconds"] == 1.5
    assert result["output_tokens_per_second"] == 1
    assert result["hit_rate"] == 0.25
    assert result["peak_gpu_memory_bytes"] == 7


def test_sweep_prompts_are_all_different(script, make):
    seen = []

    def recording_engine(**changes):
        engine = make(**changes)
        original = engine.add_request

        def add_request(prompt, params):
            seen.append(tuple(prompt))
            return original(prompt, params)

        engine.add_request = add_request
        return engine

    options = small_options(script, runs=2)
    results = script.sweep(recording_engine, ChatTokenizer(), options, TOKENS, False)
    results |= script.mixed_prompts(recording_engine, ChatTokenizer(), options, TOKENS)

    assert [entry["concurrency"] for entry in results["sweep"]] == [1, 3]
    assert len(seen) == len(set(seen)) == 2 * (2 + 6 + 4)
    assert sorted({len(prompt) for prompt in seen}) == [40, 90]
    for entry in results["sweep"]:
        assert all(run["reused_tokens"] == 0 for run in entry["runs"])
    mixed = results["mixed"]
    assert mixed["asks_for_chunked_prefill"] == (mixed["p99_gap_over_median"] > 2)


@pytest.mark.parametrize(("part", "engines"), [("sweep", 2), ("mixed", 1), ("prefix_cache", 6)])
def test_only_one_kv_cache_exists_at_a_time(script, make, monkeypatch, part, engines):
    caches = []

    def tracking_engine(**changes):
        gc.collect()
        assert [cache for cache in caches if cache() is not None] == []
        engine = make(**changes)
        caches.append(weakref.ref(engine.kv_cache[0][0]))
        return engine

    monkeypatch.setattr(script.kernels, "triton", object())
    arguments = (tracking_engine, ChatTokenizer(), small_options(script), TOKENS)
    if part == "sweep":
        script.sweep(*arguments, True)
    elif part == "mixed":
        script.mixed_prompts(*arguments)
    else:
        script.prefix_cache(*arguments)
    assert len(caches) == engines


def test_sweep_needs_triton_on_a_gpu(script, monkeypatch):
    monkeypatch.setattr(script.kernels, "triton", None)
    with pytest.raises(RuntimeError, match="Triton"):
        script.sweep(None, None, script.Options(), TOKENS, True)


def test_reference_attention_is_only_switched_for_its_part(script, monkeypatch):
    installed = object()
    monkeypatch.setattr(script.kernels, "triton", installed)
    with script.attention("triton"):
        assert script.kernels.triton is installed
    with pytest.raises(ZeroDivisionError), script.attention("reference"):
        assert script.kernels.triton is None
        1 / 0  # noqa: B018
    assert script.kernels.triton is installed


def test_prefix_cache_scenarios(script, make):
    results = script.prefix_cache(make, ChatTokenizer(), small_options(script), TOKENS)
    on, off = (
        {e["scenario"]: e["runs"][0] for e in results["prefix_cache"] if e["caching"] == setting}
        for setting in ("on", "off")
    )
    assert all(run["reused_tokens"] == run["hit_rate"] == 0 for run in off.values())
    assert on["cold"]["reused_tokens"] == on["unrelated"]["reused_tokens"] == 0
    assert (on["identical"]["reused_tokens"], on["identical"]["hit_rate"]) == (4 * 48, 1)
    assert (on["shared"]["reused_tokens"], on["shared"]["hit_rate"]) == (3 * 64, 0.75)
    assert 0 < on["pressure"]["hit_rate"] < 1
    assert on["pressure"]["num_evictions"] > 0
    assert on["concurrent, empty cache"]["reused_tokens"] == 0
    assert on["concurrent, warm cache"]["reused_tokens"] == 3 * 64
    for name, run in on.items():
        assert run["prompt_tokens"] == off[name]["prompt_tokens"]


def test_command_writes_every_part(script, tiny_checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(crowdserve.tokenizer, "Tokenizer", ChatTokenizer)
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(script, "DEFAULTS", small_options(script))
    monkeypatch.setattr(
        script,
        "LLMEngine",
        lambda config, model: LLMEngine(config, model=model, tokenizer=ChatTokenizer()),
    )
    script.main(
        f"--model {tiny_checkpoint} --device cpu --num-blocks 256 --warmup-runs 1 --runs 1".split()
    )

    (markdown,) = tmp_path.glob("*-engine.md")
    (data,) = tmp_path.glob("*-engine.json")
    results, text = json.loads(data.read_text()), markdown.read_text()
    assert {"sweep", "mixed", "hugging_face", "prefix_cache", "runtime"} <= set(results)
    assert results["options"]["warmup_runs"] == 1
    speeds = {e["implementation"]: e["summary"] for e in results["runtime"]["implementations"]}
    assert set(speeds) == {"C++", "Python"}
    for title in (
        "Concurrency sweep",
        "Mixed prompt lengths",
        "Hugging Face",
        "Prefix cache",
        "C++ and Python runtime",
    ):
        assert f"## {title}" in text
    assert str(tiny_checkpoint) not in data.read_text() + text


@pytest.fixture(scope="module")
def step_script():
    return load("benchmark_step")


def step_options(step_script, **changes):
    values = {"warmup_runs": 1, "runs": 2, "concurrency": (1, 8), "prompt_tokens": 40}
    values |= {"steps": 8, "profiled_steps": 4, "operations": 3}
    return step_script.Options(**(values | changes))


@pytest.mark.parametrize("with_graphs", [False, True])
def test_step_benchmark_leaves_the_engine_unchanged(
    step_script, tiny_checkpoint, monkeypatch, with_graphs
):
    engine = make_engine(tiny_checkpoint, max_num_seqs=8)
    if with_graphs:
        replayed = use_stand_in_graphs(engine, monkeypatch)
    before = (
        engine.runtime,
        engine.model,
        engine_module.sample_batch,
        engine_module.to_model_inputs,
    )
    options = step_options(step_script)
    entries = step_script.benchmark(engine, ChatTokenizer(), options, TOKENS)

    after = (
        engine.runtime,
        engine.model,
        engine_module.sample_batch,
        engine_module.to_model_inputs,
    )
    assert before == after
    assert "_advance" not in vars(engine)
    if with_graphs:
        assert not {"load", "replay"} & set(vars(engine.decode_graphs))
        assert set(replayed) == {1, 8}
    assert not engine.has_unfinished_requests()
    assert engine.stats()["active_blocks"] == 0
    assert [entry["concurrency"] for entry in entries] == [1, 8]
    for entry in entries:
        assert len(entry["runs"]["steps"]) == 2
        assert sum(entry["shares"].values()) == pytest.approx(1)
        assert all(entry["parts"][name]["median"] > 0 for name in step_script.STEP_PARTS)
        assert entry["overhead_share"] is None
        assert len(entry["profile"]["operations"]) == 3

    env = {"commit": "c", "gpu": None, "driver": None, "cuda": None, "device": "cpu", "cpu": "x"}
    env |= {"pytorch": "2", "triton": None, "config": {"dtype": "float32"}}
    results = {"environment": env, "options": vars(options), "steps": entries}
    results["graphs"] = step_script.graphs_summary(engine)
    text = step_script.report(results)
    assert ("CUDA Graphs: on. Recording 4 graphs took" in text) == with_graphs
    assert ("CUDA Graphs: off." in text) != with_graphs
    assert "| launching the model |" in text
    assert "Asks for CUDA Graphs" not in text

    for entry, share in zip(entries, (0.9, 0.31), strict=True):
        entry["overhead_share"] = share
        entry["profile"]["gpu_busy_seconds_per_step"] = 0.001
    text = step_script.report(results)
    assert "Asks for CUDA Graphs (overhead above 30% at 8 requests): yes." in text
    assert "| GPU busy (profiler) | 1.00 | 1.00 |" in text


def test_overlapping_kernels_count_once(step_script):
    kernels = [
        {"ts": 10, "dur": 5},
        {"ts": 0, "dur": 4},
        {"ts": 11, "dur": 2},
        {"ts": 14, "dur": 3},
    ]
    assert step_script.busy_seconds(kernels) == pytest.approx(11e-6)


def test_missing_gpu_kernels_are_an_error(step_script, tiny_checkpoint, monkeypatch):
    engine = make_engine(tiny_checkpoint, max_num_seqs=8)
    monkeypatch.setattr(step_script, "timed_steps", lambda *args: [])
    monkeypatch.setattr(engine, "device", type("Device", (), {"type": "cuda"}))
    with pytest.raises(RuntimeError, match="no GPU kernels"):
        step_script.profile_steps(engine, 1, step_options(step_script))


def test_parts_worth_a_change(step_script):
    shares = dict.fromkeys(step_script.STEP_PARTS, 0.05)
    entries = [
        {"concurrency": 8, "shares": shares | {"sampling": 0.1}},
        {"concurrency": 32, "shares": shares | {"update": 0.2}},
        {"concurrency": 64, "shares": shares | {"scheduling": 0.5}},
    ]
    assert step_script.parts_worth_a_change(entries) == ["sampling", "update"]


def test_step_command(step_script, script, tiny_checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(crowdserve.tokenizer, "Tokenizer", ChatTokenizer)
    monkeypatch.setattr(step_script, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(step_script, "DEFAULTS", step_options(step_script, concurrency=(2,)))
    command = f"--model {tiny_checkpoint} --device cpu --num-blocks 64 --warmup-runs 0 --runs 1"
    step_script.main(command.split())
    (data,) = tmp_path.glob("*-decode-step.json")
    assert json.loads(data.read_text())["steps"][0]["concurrency"] == 2
    assert "Time of one decode step" in next(tmp_path.glob("*.md")).read_text()
