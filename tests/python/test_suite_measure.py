import contextlib
import itertools
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_benchmark_engine import load
from test_compare_engines import FAKE_SERVER, SpacedTokenizer
from test_server import serve


@pytest.fixture(scope="module", autouse=True)
def modules_for_client_processes():
    folder = str(Path(__file__).parents[2] / "benchmarks")
    sys.path.insert(0, folder)
    yield
    sys.path.remove(folder)


@pytest.fixture(scope="module")
def loads():
    return load("suite_load")


@pytest.fixture(scope="module")
def script():
    return load("suite_measure")


@pytest.fixture(scope="module")
def plans():
    return load("suite_plan")


@pytest.fixture(scope="module")
def pool(loads):
    with loads.client_pool() as processes:
        yield processes


class TextTokenizer(SpacedTokenizer):
    stop_token_ids = frozenset({9})
    tokenizer = SimpleNamespace(
        vocab_size=3000,
        apply_chat_template=lambda messages, **options: "1500 " * len(messages[0]["content"]),
    )


@pytest.fixture
def context(script, loads, pool, tmp_path, monkeypatch):
    """Small settings, and every server is a script that answers at once."""
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER.replace("time.monotonic() - began < 0.3", "False"))
    engines = load("compare_engines")
    monkeypatch.setattr(
        engines,
        "server_command",
        lambda engine, python, model, port, fast: [sys.executable, str(server), str(port)],
    )
    monkeypatch.setattr(engines, "gpu_memory_used", lambda: 0)
    monkeypatch.setattr(script, "client_pool", lambda: contextlib.nullcontext(pool))
    monkeypatch.setattr(script, "cache_tokens", lambda engine, running: 1000)
    (tmp_path / "work").mkdir()
    (tmp_path / "azure-conversations.csv").write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n" + "t,20,4\nt,30,6\nt,9000,5\nt,20,5000\n" * 3
    )
    questions = [{"question": "q" * n, "answer": f"so\n#### {n},000"} for n in range(17, 24)]
    (tmp_path / "gsm8k-test.jsonl").write_text("\n".join(map(json.dumps, questions)))
    point = script.Point
    settings = script.Settings(
        output_tokens=4,
        warmup=point(2, 1, prompt_tokens=20),
        load=(point(1, 3, prompt_tokens=20), point(3, 2, prompt_tokens=8, shared_tokens=32)),
        rates=(5, 40, 80),
        rate_seconds=0.5,
        crowd_clients=6,
        questions=(1, 6),
        crowd_runs=2,
        merging=(script.Crowd(1), script.Crowd(6, 1.0), script.Crowd(2, own_limits=True)),
        exam_clients=4,
        soak_rate=20,
        soak_seconds=1,
    )
    return script.Context(
        places=engines.Places(tmp_path / "engines", str(tmp_path), tmp_path / "work"),
        tokenizer=TextTokenizer(),
        token_range=(1000, 3000),
        settings=settings,
        data=tmp_path,
        monitor=loads.GpuMonitor(command=("no-such-program",)),
    )


def record(loads, submitted, first, last, tokens=11, text="text", gaps=()):
    return loads.Record(submitted, first, last, 100, tokens, text, list(gaps))


def test_measure(loads):
    clients = [
        [record(loads, 0, 5.0, 6.0), record(loads, 6.0, 6.1, 6.3, gaps=[0.1, 0.3])],
        [record(loads, 0, 1.0, 2.0), "TimeoutError()", record(loads, 2.0, 3.0, 10.0)],
    ]
    result = loads.measure(clients, skip_first=True)
    assert (result["requests"], result["counted_requests"], result["failed_requests"]) == (5, 3, 1)
    assert result["first_failures"] == ["TimeoutError()"]
    assert result["seconds"] == 10
    assert result["output_tokens_per_second"] == pytest.approx(4.4)
    assert result["requests_per_second"] == pytest.approx(0.4)
    assert result["first_token_seconds"]["mean"] == pytest.approx(0.55)
    assert result["first_token_seconds"]["max"] == pytest.approx(1.0)
    assert result["seconds_per_token"]["mean"] == pytest.approx(0.36)
    assert result["gap_seconds"]["mean"] == pytest.approx(0.2)
    assert result["share_within_limits"] == {
        "interactive": pytest.approx(1 / 3),
        "relaxed": pytest.approx(1 / 3),
    }
    assert loads.measure(clients)["first_token_seconds"]["max"] == 5.0


def test_percentiles(loads):
    values = [float(value) for value in range(1, 101)]
    random.Random(0).shuffle(values)
    assert loads.spread(values) == {
        "mean": 50.5,
        "p50": 51,
        "p90": 91,
        "p95": 96,
        "p99": 100,
        "max": 100,
    }
    assert loads.spread([]) is None


def test_clients_keep_their_order_and_failures(loads, pool, tiny_checkpoint):
    request = loads.Request
    clients = [
        loads.Client(0.0, (request("1000 1001", 3), request("1002 1003 1004", 5))),
        loads.Client(0.2, (request("", 3),)),
        loads.Client(0.0, (request("1005", 40, leave_after=2),)),
        loads.Client(0.0, (request("1006", 7),)),
        loads.Client(0.0, (request("1007 1008", 6, ignore_eos=False),)),
    ]
    with serve(tiny_checkpoint) as running:
        replies = loads.run_load(pool, running.port, clients)
        running.wait_for_stats(num_running=0, active_blocks=0)
    counts = [
        [r if isinstance(r, str) else (r.prompt_tokens, r.completion_tokens) for r in client]
        for client in replies
    ]
    assert counts[0] == [(2, 3), (3, 5)]
    assert "400" in counts[1][0]
    assert counts[2] == [(0, 2)]
    assert counts[3] == [(1, 7)]
    first, second = replies[0]
    assert first.last <= second.submitted
    assert 0 < len(second.gaps) < 5
    assert sum(second.gaps) == pytest.approx(second.last - second.first, abs=0.05)
    assert len(loads.raw(replies)[0][0]) == 5


def test_all_requests_failing_is_an_error(loads, pool):
    with pytest.raises(RuntimeError, match="all 2 requests failed"):
        loads.run_load(pool, 1, [loads.Client(0.0, (loads.Request("1", 3),) * 2)])


def test_requests_end_at_the_time_limit(loads, pool, tiny_checkpoint):
    requests = tuple(loads.Request("1000", 40) for _ in range(500))
    with serve(tiny_checkpoint) as running:
        ((first, *_, last),) = loads.run_load(
            pool, running.port, [loads.Client(0.0, requests)], seconds=2
        )
    assert isinstance(first, loads.Record)
    assert last == "TimeoutError()"


def test_clients_wait_for_the_slowest_process(loads, pool):
    pool.submit(time.sleep, 1.5)
    with load("compare_client").stand_in_server(7) as port:
        clients = [loads.Client(0.0, (loads.Request("text", 3),)) for _ in range(8)]
        replies = loads.run_load(pool, port, clients)
    submitted = [reply.submitted for (reply,) in replies]
    assert max(submitted) - min(submitted) < 0.5


def test_arrivals(loads):
    times = loads.arrival_times(random.Random(1), 50, 100)
    assert times == sorted(times)
    assert 0 < times[0] and times[-1] < 100
    assert len(times) == pytest.approx(5000, rel=0.05)
    gaps = [later - earlier for earlier, later in itertools.pairwise(times)]
    assert sum(gap > 0.02 for gap in gaps) / len(gaps) == pytest.approx(0.368, abs=0.03)


def test_gpu_monitor(loads):
    lines = "print('150.5, 2000, 90', flush=True); print('[N/A], 3000, [N/A]', flush=True)"
    monitor = loads.GpuMonitor((sys.executable, "-c", f"{lines}; import time; time.sleep(60)"))
    began = time.perf_counter()
    with monitor.running():
        while len(monitor.samples) < 2:
            time.sleep(0.01)
    assert monitor.between(began, time.perf_counter()) == {
        "watts": 150.5,
        "gpu_memory_mib": 3000,
        "gpu_busy_percent": 90,
    }
    nothing = {"watts": None, "gpu_memory_mib": None, "gpu_busy_percent": None}
    assert monitor.between(0, 0) == nothing
    with loads.GpuMonitor(("no-such-program",)).running() as missing:
        assert missing.between(0, 1e9) == nothing


@pytest.mark.parametrize(
    ("text", "number"),
    [
        (r"first 3, so \boxed{1,234}. Done in 5 steps", 1234),
        (r"\boxed{3} and then \boxed{\$18.50}", 18.5),
        ("the answer is -7.", -7),
        ("18.00", 18),
        (r"\boxed{none} 5", None),
        ("no number", None),
    ],
)
def test_number_in_an_answer(script, text, number):
    assert script.number_in(text) == number


def test_points_part(script, plans, context):
    saved, rows = [], []
    context.save = lambda result: saved.append(len(result["points"]))
    context.save_raw = rows.append
    results = [
        script.run_step(context, plans.Step("load", name, 1, 1)) for name in ("vllm", "crowdserve")
    ]
    for result in results:
        first, second = result["points"]
        assert (first["clients"], first["prompt_tokens"], first["requests"]) == (1, 20, 3)
        assert first["sent_prompt_tokens"] == 60
        assert first["counted_requests"] == 2
        assert (second["clients"], second["shared_tokens"], second["requests"]) == (3, 32, 6)
        assert second["sent_prompt_tokens"] == 6 * 40
        assert second["failed_requests"] == 0
        assert (result["kv_cache_tokens"], second["watts"]) == (1000, None)
    assert saved == [1, 2, 1, 2]
    assert [len(points) for points in rows] == [2, 2]


def test_every_engine_gets_the_same_requests(script, plans, context):
    def requests(name, repeat=1):
        rng, new_text = context.texts(plans.Step("load", name, repeat, 1), "point")
        return script.closed_loop(rng, new_text, context.settings.load[1], 4)

    clients = requests("vllm")
    assert clients == requests("sglang")
    assert clients != requests("vllm", repeat=2)
    prompts = [request.prompt for client in clients for request in client.requests]
    token_ids = [context.tokenizer.encode(prompt) for prompt in prompts]
    assert {len(ids) for ids in token_ids} == {40}
    assert len({tuple(ids[:32]) for ids in token_ids}) == 1
    assert len({tuple(ids[32:]) for ids in token_ids}) == 6


def test_traffic_part_stops_when_the_server_is_overloaded(script, plans, context, monkeypatch):
    step = plans.Step("traffic", "vllm", 1, 1)
    assert [point["rate"] for point in script.run_step(context, step)["points"]] == [5, 40, 80]
    measure = script.measure

    def slow(replies, skip_first=False):
        result = measure(replies, skip_first)
        share = 0.4 if result["requests"] > 8 else 1.0
        return result | {"share_within_limits": {"interactive": 0, "relaxed": share}}

    monkeypatch.setattr(script, "measure", slow)
    assert [point["rate"] for point in script.run_step(context, step)["points"]] == [5, 40]


def test_crowd_part(script, plans, context):
    result = script.run_step(context, plans.Step("crowd", "crowdserve-sharing", 1, 1))
    assert result["flags"] == ["--shared-replies"]
    kinds = [(point["questions"], point["spread_seconds"]) for point in result["points"]]
    assert kinds == [(1, 0.0), (6, 0.0), (1, 1.0)]
    assert all(len(point["runs"]) == 2 for point in result["points"])
    assert result["points"][-1]["runs"][0]["seconds"] > 0.5
    assert result["clients_alone_seconds"] > 0


def test_merging_part(script, plans, context, monkeypatch):
    seen = []

    def run_load(pool, port, clients):
        seen.append([client.requests[0] for client in clients])
        return load("suite_load").run_load(pool, port, clients)

    monkeypatch.setattr(script, "run_load", run_load)
    result = script.run_step(context, plans.Step("merging", "vllm", 1, 1))
    kinds = [(p["questions"], p["spread_seconds"], p["own_limits"]) for p in result["points"]]
    crowds = [(1, 0.0, False), (6, 1.0, False), (2, 0.0, True)]
    assert kinds == [crowd for crowd in crowds for _ in range(2)]
    assert [point["way"] for point in result["points"]] == ["direct", "proxy"] * 3
    assert all(run["failed_requests"] == 0 for p in result["points"] for run in p["runs"])
    assert result["clients_alone_proxy_seconds"] > 0

    without_an_engine = 2
    prompts = [{request.prompt for request in run} for run in seen[without_an_engine:]]
    assert len(set.union(*prompts)) == sum(map(len, prompts))
    limits = [[request.output_tokens for request in run] for run in seen[-6:]]
    assert limits[0] == limits[1] != limits[2]
    assert all(64 <= limit <= 191 for run in limits for limit in run)

    alone = script.run_step(context, plans.Step("merging", "crowdserve-sharing", 1, 1))
    assert [point["way"] for point in alone["points"]] == ["direct"] * 3


def test_quality_part(script, plans, context, monkeypatch):
    def replies(pool, port, clients, seconds):
        def answer(request):
            count = len(context.tokenizer.encode(request.prompt)) - len(script.QUESTION) + 12
            text = rf"\boxed{{{count}000}}" if count % 2 else "no idea"
            return load("suite_load").Record(0.0, 0.1, 0.2, 1, 5, f" {text}\n")

        found = [[answer(request) for request in client.requests] for client in clients]
        found[0][0] = "TimeoutError()"
        return found

    monkeypatch.setattr(script, "run_load", replies)
    result = script.run_step(context, plans.Step("quality", "vllm", 1, 1))
    assert result["correct"] == [None, False, True, False, True, False, True]
    assert result["texts"][:3] == [None, "no idea", r"\boxed{19000}"]


def test_last_clients_get_time_for_their_replies(script, loads, monkeypatch):
    limits = []
    settings = script.Settings()

    def run_load(pool, port, clients, seconds):
        limits.append(seconds)
        return [[record(loads, 0, 1, 2)]]

    monkeypatch.setattr(script, "run_load", run_load)
    context = SimpleNamespace(monitor=loads.GpuMonitor())
    clients = [loads.Client(settings.soak_seconds, ()), loads.Client(0.0, ())]
    script.run_point(context, None, SimpleNamespace(port=1), clients, skip_first=False)
    assert limits == [settings.soak_seconds + 600]


def test_soak_part_with_the_real_server(script, plans, context, tiny_checkpoint, monkeypatch):
    running = load("compare_engines").Running

    @contextlib.contextmanager
    def server(engine, places, prompt, flags):
        with serve(tiny_checkpoint) as real:
            yield running(real.port, 1.0, 0, Path("log"))

    monkeypatch.setattr(script, "server", server)
    rows = []
    context.save_raw = rows.append
    result = script.run_step(context, plans.Step("soak", "crowdserve", 1, 1))
    stats = result["stats_after"]
    assert result["requests"] == len(rows[0]) > 5
    assert result["failed_requests"] == 0
    assert (stats["num_running"], stats["num_waiting"], stats["active_blocks"]) == (0, 0, 0)
    assert result["last_third"]["requests"] > 0


def test_cache_size_comes_from_the_engine(script, tmp_path):
    log = tmp_path / "log"
    log.write_text("GPU KV cache size: 1,234,560 tokens, max_total_num_tokens=98765, x=1")
    running = SimpleNamespace(log=log)
    assert script.cache_tokens("vllm", running) == 1234560
    assert script.cache_tokens("sglang", running) == 98765
    log.write_text("nothing")
    assert script.cache_tokens("vllm", running) is None


def test_hugging_face_replies_do_not_depend_on_the_padding(tiny_hf):
    worker = load("suite_worker")
    engine = SimpleNamespace(torch=torch, model=tiny_hf)
    rng = random.Random(0)
    prompts = [[rng.randrange(1000, 3000) for _ in range(count)] for count in (9, 3, 17, 5, 12)]
    work = {"stop_token_ids": [7, 8], "output_tokens": 6, "batch": 3}
    together = worker.replies(engine, prompts, work)
    assert together == [worker.replies(engine, [prompt], work)[0] for prompt in prompts]
    assert all(len(reply) == 6 for reply in together)
    stopped = worker.replies(engine, prompts, work | {"stop_token_ids": [together[2][2]]})
    assert stopped[2] == together[2][: together[2].index(together[2][2])]


def test_hugging_face_times(script, plans, context, monkeypatch):
    worker = load("suite_worker")

    class Engine:
        def generate(self, prompts, output_tokens):
            time.sleep(0.01 * output_tokens)
            return [[1] * output_tokens for _ in prompts]

    def run(context, work):
        return worker.run(Engine(), {"first_prompt": [1]} | json.loads(json.dumps(work))), 3.0

    monkeypatch.setattr(script, "hugging_face", run)
    result = script.run_step(context, plans.Step("load", "hugging-face", 1, 1))
    assert result["start_seconds"] == 3.0
    assert [point["clients"] for point in result["points"]] == [
        size for size in context.settings.batches for _ in range(context.settings.batch_runs)
    ]
    point = result["points"][-1]
    assert point["first_token_seconds"]["p50"] == pytest.approx(0.01, rel=0.5)
    assert point["reply_seconds"]["p50"] == pytest.approx(0.04, rel=0.5)
    assert point["output_tokens_per_second"] == pytest.approx(64 * 4 / 0.04, rel=0.5)
