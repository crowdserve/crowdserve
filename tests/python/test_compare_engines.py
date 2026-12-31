import asyncio
import json
import os
import random
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from test_benchmark_engine import load
from test_benchmark_multi_turn import ChatTokenizer
from test_server import serve

FAKE_SERVER = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

began = time.monotonic()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *arguments):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if time.monotonic() - began < 0.3:
            self.send_error(503)
            return
        count = 0 if body["prompt"].startswith("stopped") else body["max_tokens"]
        usage = {"prompt_tokens": len(body["prompt"].split()), "completion_tokens": count}
        word = "" if body["prompt"].startswith("silent") else "a "
        choices = [[{"text": text}] for text in ["", *[word] * (count - 1), ""]]
        events = [json.dumps({"choices": choice, "usage": None}) for choice in choices]
        events += [json.dumps({"choices": [], "usage": usage}), "[DONE]"]
        stream = "".join(f"data: {event}\\n\\n" for event in events).encode()
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for start in range(0, len(stream), 50):
            piece = stream[start : start + 50]
            self.wfile.write(f"{len(piece):x}\\r\\n".encode() + piece + b"\\r\\n")
        self.wfile.write(b"0\\r\\n\\r\\n")

ThreadingHTTPServer.request_queue_size = 100
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.fixture(scope="module")
def script():
    return load("compare_engines")


@pytest.fixture
def places(script, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "work").mkdir()
    return script.Places(tmp_path / "engines", str(tmp_path / "model"), tmp_path / "work")


@pytest.fixture
def fake_servers(script, tmp_path, monkeypatch):
    file = tmp_path / "server.py"
    file.write_text(FAKE_SERVER)
    started = []

    def command(engine, python, model, port, fast):
        started.append((engine, fast))
        return [sys.executable, str(file), str(port)]

    monkeypatch.setattr(script, "server_command", command)
    monkeypatch.setattr(script, "gpu_memory_used", lambda: 0)
    return started


def small_options(script, **changes):
    values = {"warmup_runs": 1, "runs": 2, "starts": 2, "concurrency": (1, 3)}
    values |= {"requests_per_client": 2, "prompt_tokens": 20, "output_tokens": 6}
    values |= {"shared_concurrency": 2, "prefix_tokens": 32, "own_tokens": 8}
    values |= {"crowd_clients": 8, "crowd_questions": (1, 3, 8), "crowd_spread_seconds": 0.4}
    return script.Options(**(values | changes))


def new_text(count, prefix=""):
    return prefix + "word " * count


class SpacedTokenizer(ChatTokenizer):
    def encode(self, text):
        return super().encode("".join(c if c.isdigit() else " " for c in text)) or [5]

    def decode(self, token_ids):
        return super().decode(token_ids) + " "


class MergingTokenizer:
    """Like a real tokenizer, encoding a decoded text can give other tokens."""

    def encode(self, text):
        token_ids, position = [], 0
        while position < len(text):
            pair = text[position : position + 2]
            length = 2 if len(pair) == 2 and pair[0] < pair[1] < "m" else 1
            token_ids.append(text[position : position + length])
            position += length
        return [int.from_bytes(token.encode(), "big") for token in token_ids]

    def decode(self, token_ids):
        return "".join(chr(97 + token_id % 26) for token_id in token_ids)


class BreakingTokenizer(MergingTokenizer):
    def decode(self, token_ids):
        text = super().decode(token_ids)
        return "".join("\ufffd" if i % 50 == 0 else c for i, c in zip(token_ids, text, strict=True))


@pytest.mark.parametrize("tokenizer", [SpacedTokenizer(), MergingTokenizer(), BreakingTokenizer()])
def test_texts_have_the_exact_number_of_tokens(script, tokenizer):
    make = script.text_maker(tokenizer, random.Random(0), (1000, 3000))
    prefix = make(64)
    prefix_ids = tokenizer.encode(prefix)
    assert len(prefix_ids) == 64
    texts = [make(8, prefix) for _ in range(20)]
    for text in texts:
        token_ids = tokenizer.encode(text)
        assert (len(token_ids), token_ids[:64]) == (72, prefix_ids)
    assert len(set(texts)) == 20
    assert not any("\ufffd" in text for text in texts)


def test_request_to_crowdserve(script, tiny_checkpoint):
    prompt = script.text_maker(SpacedTokenizer(), random.Random(0), (1000, 3000))(20)
    with serve(tiny_checkpoint) as running:
        clients = [[prompt, prompt], [prompt]]
        records = asyncio.run(script.run_clients(running.port, clients, 12))
    script.check(records, 20, 12)
    assert len({record.text for record in records}) == 1
    assert all(record.submitted < record.first <= record.last for record in records)
    with pytest.raises(RuntimeError, match="expected 20 prompt and 13"):
        script.check(records, 20, 13)


def test_metrics(script):
    records = [
        script.Record(0.0, 1.0, 3.0, 5, 5, "a"),
        script.Record(1.0, 4.0, 8.0, 5, 5, "a"),
        script.Record(2.0, 4.0, 10.0, 5, 5, "a"),
        script.Record(2.0, 10.0, 10.0, 5, 5, ""),
    ]
    assert script.measure(records) == {
        "ttft_p50_seconds": 2.0,
        "ttft_p90_seconds": 3.0,
        "tpot_p50_seconds": 1.0,
        "tpot_p90_seconds": 1.5,
        "output_tokens_per_second": 2.0,
        "replies_without_text": 1,
    }


def test_reply_without_text_is_not_an_error(script, places, fake_servers):
    with script.server("vllm", places, "silent word") as running:
        clients = [["silent word", "word word"]]
        silent, normal = asyncio.run(script.run_clients(running.port, clients, 6))
        assert os.getsid(running.pid) == running.pid
    assert running.start_seconds > 0.3
    script.check([silent, normal], 2, 6)
    assert (silent.text, normal.text) == ("", "a " * 5)
    assert silent.submitted < silent.first <= silent.last


def test_first_reply_must_be_complete(script, places, fake_servers):
    with (
        pytest.raises(RuntimeError, match="no choices|has 0 tokens"),
        script.server("vllm", places, "stopped word"),
    ):
        pass


def test_http_part_gives_every_server_the_same_work(script, places, fake_servers):
    errors = []
    results = {"http": script.http(places, new_text, small_options(script), errors)["http"]}
    assert errors == []
    assert sorted(fake_servers) == [("crowdserve", False), ("sglang", False), ("vllm", False)]
    for entry in results["http"]:
        points = [(point["name"], point["clients"]) for point in entry["points"]]
        assert points == [("sweep", 1), ("sweep", 3), ("shared", 2)]
        assert all(len(point["runs"]) == 2 for point in entry["points"])


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
        module = load("compare_client")
        patch.setattr(module, "HEAD_START_SECONDS", 0.25)
        yield module


@pytest.fixture(scope="module")
def pool(script, client):
    with client.client_processes() as processes:
        yield processes


def test_crowd_metrics(script):
    records = [
        script.Record(1.0, 1.5, 3.0, 5, 5, "a"),
        script.Record(1.0, 2.0, 5.0, 5, 5, "a"),
        script.Record(2.0, 5.0, 6.0, 5, 5, "a"),
        script.Record(2.0, 9.0, 9.0, 5, 5, ""),
    ]
    assert script.measure_crowd(records) == {
        "all_complete_seconds": 8.0,
        "ttft_p50_seconds": 1.0,
        "ttft_p99_seconds": 3.0,
        "reply_p50_seconds": 4.0,
        "replies_without_text": 1,
    }


def test_crowd_asks_new_questions_in_every_run(script):
    numbers = iter(range(1000))
    options = small_options(script, warmup_runs=3)
    workloads = script.crowd_workloads(lambda count: f"{count} {next(numbers)}", options)
    kinds = [(workload["questions"], workload["spread_seconds"]) for workload in workloads]
    assert kinds == [(1, 0.0), (3, 0.0), (8, 0.0), (1, 0.4)]
    seen = set()
    for workload in workloads:
        assert len(workload["runs"]) == 1 + 2
        for run in workload["runs"]:
            questions = {prompt for _, prompt in run}
            assert (len(run), len(questions)) == (8, workload["questions"])
            assert not questions & seen
            seen |= questions
    delays = [delay for delay, _ in workloads[-1]["runs"][0]]
    assert delays == pytest.approx([0.05 * i for i in range(8)])


def test_clients_in_several_processes(client, pool):
    prompts = ["first question", "second question"] * 8
    with client.stand_in_server(7) as port:
        together = client.run_crowd(pool, port, [(0.0, prompt) for prompt in prompts], 5)
        arrivals = [(0.5 * i, prompt) for i, prompt in enumerate(prompts[:3])]
        spread = client.run_crowd(pool, port, arrivals, 5)
    assert len(together) == 16
    for record in together + spread:
        counts = record.prompt_tokens, record.completion_tokens, record.text
        assert counts == (7, 5, " word" * 5)
        assert record.submitted < record.first <= record.last
    times = sorted(record.submitted for record in spread)
    assert len(times) == 3
    assert times[-1] - times[0] > 0.6


def test_client_process_that_is_late_is_an_error(client):
    with pytest.raises(RuntimeError, match="not ready"):
        client.send_share(1, [(0.0, "question")], 0.0, 5)


def test_client_process_that_dies_is_an_error(client):
    with client.client_processes() as processes:
        processes.submit(os._exit, 1)
        with pytest.raises(BrokenProcessPool):
            client.run_crowd(processes, 1, [(0.0, "question")] * 4, 5)


def test_crowd_shares_replies_of_crowdserve(script, client, pool, tiny_checkpoint):
    make = script.text_maker(SpacedTokenizer(), random.Random(0), (1000, 3000))
    questions = [make(20), make(20)]
    with serve(tiny_checkpoint) as running:
        arrivals = [(0.0, questions[i % 2]) for i in range(16)]
        records = client.run_crowd(pool, running.port, arrivals, 12)
        shared = running.json("/stats")[1]["shared_requests"]
    script.check(records, 20, 12)
    assert shared > 0
    assert len({record.text for record in records}) <= 2


def test_crowd_part(script, client, places, fake_servers, monkeypatch):
    flags = []
    server = script.server

    def watched(engine, *arguments, **options):
        flags.append((engine, options["flags"]))
        return server(engine, *arguments, **options)

    monkeypatch.setattr(script, "server", watched)
    options, errors = small_options(script, runs=1), []
    results = script.crowd(places, new_text, options, errors)
    assert errors == []
    assert sorted(flags) == [
        ("crowdserve", ()),
        ("crowdserve", ("--shared-replies",)),
        ("sglang", ()),
        ("vllm", ()),
    ]
    assert len(results["crowd"]) == 4
    for entry in results["crowd"]:
        assert [point["questions"] for point in entry["points"]] == [1, 3, 8, 1]
        assert all(len(point["runs"]) == 1 for point in entry["points"])
        assert entry["points"][-1]["summary"]["all_complete_seconds"]["median"] > 0.3
    assert results["crowd_clients_alone"]["all_complete_seconds"]["median"] > 0


@pytest.mark.parametrize(
    ("others", "changes", "verdict"),
    [((2.0, 2.0), "-50% and -50%", "yes"), ((2.0, 1.05), "-50% and -5%", "no")],
)
def test_rule_for_the_crowd_claim(script, others, changes, verdict):
    def entry(engine, settings, seconds):
        keys = ("all_complete", "ttft_p50", "ttft_p99", "reply_p50")
        points = []
        for questions, value in zip((1, 20, 256), seconds, strict=True):
            summary = {f"{key}_seconds": {"median": value, "p90": value} for key in keys}
            point = {"questions": questions, "spread_seconds": 0.0, "summary": summary}
            points.append(point | {"runs": [{"replies_without_text": 1}]})
        return {"engine": engine, "settings": settings, "points": points}

    entries = [
        entry("vllm", "default", (*others, 1.0)),
        entry("crowdserve", "default", (9.0, 9.0, 9.0)),
        entry("crowdserve", "sharing on", (1.0, 1.0, 9.0)),
    ]
    alone = {"all_complete_seconds": {"median": 0.5}}
    text = "\n".join(script.crowd_section(entries, alone, script.asdict(script.Options())))
    assert "against vLLM, time until all replies are complete, with 1 and 20" in text
    assert f"{changes}. At least 10% less in both cases (D-066): {verdict}." in text
    assert "against SGLang" not in text
    assert "65,536 tokens per second" in text
    assert "which have no TTFT: 9." in text


def test_startup_deletes_or_keeps_the_caches(script, places, fake_servers, monkeypatch):
    seen = []
    command = script.server_command

    def look_at_caches(engine, python, model, port, fast):
        caches = places.work / "caches" / engine
        marker = caches / f"{fast}"
        seen.append(marker.exists())
        caches.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return command(engine, python, model, port, fast)

    monkeypatch.setattr(script, "server_command", look_at_caches)
    options, errors = small_options(script), []
    kept = script.startup(places, new_text, options, errors, keep=True)["startup_kept"]
    assert seen == [False, True, True] * 6
    seen.clear()
    script.startup(places, new_text, options, errors, keep=False)
    assert (seen, errors) == ([False] * 18, [])
    assert len(kept) == 6
    assert all(run["seconds"] > 0.3 for entry in kept for run in entry["runs"])


def test_failing_server_is_reported_and_the_others_run(script, places, fake_servers, monkeypatch):
    command = script.server_command

    def broken(engine, *arguments):
        if engine == "vllm":
            return [sys.executable, "-c", "raise SystemExit('no such flag')"]
        return command(engine, *arguments)

    monkeypatch.setattr(script, "server_command", broken)
    errors = []
    results = script.http(places, new_text, small_options(script), errors)["http"]
    assert sorted(entry["engine"] for entry in results) == ["crowdserve", "sglang"]
    ((part, engine, message),) = [tuple(error.values()) for error in errors]
    assert (part, engine) == ("http", "vllm")
    assert "exit code 1" in message and "no such flag" in message


def test_engines_do_not_run_in_the_repository(script, places, monkeypatch):
    show_folder = [sys.executable, "-c", "import os; raise SystemExit('in ' + os.getcwd())"]
    monkeypatch.setattr(script, "server_command", lambda *arguments: show_folder)
    monkeypatch.setattr(script, "gpu_memory_used", lambda: 0)
    with (
        pytest.raises(RuntimeError, match=f"in {places.work.resolve()}\n"),
        script.server("crowdserve", places, "text"),
    ):
        pass


@pytest.mark.parametrize("engine", ["crowdserve", "vllm", "sglang"])
def test_commands_share_the_settings(script, engine):
    python = Path("/engines") / engine / "bin" / "python"
    normal = script.server_command(engine, python, "/weights", 9000, False)
    fast = script.server_command(engine, python, "/weights", 9000, True)
    assert fast == normal + script.FAST_START[engine]
    assert normal[0].startswith(f"/engines/{engine}/bin/")
    assert {"/weights", "4096", "0.85", "9000"} <= set(normal)


def test_caches_stay_in_one_folder(script, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/elsewhere")
    monkeypatch.setenv("PYTHONPATH", "/project")
    environment = script.engine_environment(Path("/engines/vllm/bin/python"), tmp_path / "vllm")
    assert environment["HOME"] == str(tmp_path / "vllm")
    assert Path(environment["TMPDIR"]).is_dir()
    assert environment["PATH"].startswith("/engines/vllm/bin:")
    assert not {"XDG_CACHE_HOME", "PYTHONPATH"} & set(environment)


class FakeEngine:
    def __init__(self, exact_from=None):
        self.exact_from = exact_from
        self.temperature = 0

    def generate(self, prompts, output_tokens):
        exact = self.exact_from is None or self.temperature >= self.exact_from
        return [[prompt[0] if exact else -1] * output_tokens for prompt in prompts]


def test_worker(script):
    worker = sys.modules["compare_worker"]
    work = {"output_tokens": 4, "test_prompt": [7], "test_output_tokens": 3, "greedy": None}
    work["batches"] = {"1": [[[1]], [[2]]], "2": [[[1], [2]], [[3], [4]]]}
    result = worker.run(FakeEngine(), work)
    assert result["test_output"] == [7, 7, 7]
    assert {count: len(seconds) for count, seconds in result["seconds"].items()} == {"1": 2, "2": 2}

    class Nano(FakeEngine):
        choose_temperature = worker.NanoVLLM.choose_temperature

    work["greedy"] = [7, 7, 7]
    result = worker.run(Nano(exact_from=1e-7), work)
    assert (result["temperature"], result["test_output"]) == (1e-6, [7, 7, 7])
    result = worker.run(Nano(exact_from=1), work)
    assert (result["temperature"], result["test_output"]) == (1.1e-10, [-1, -1, -1])

    work["output_tokens"] = 0
    broken = FakeEngine()
    broken.generate = lambda prompts, count: [[1]]
    with pytest.raises(RuntimeError, match="expected 0 tokens"):
        worker.run(broken, work)


def test_equal_start(script):
    assert script.equal_start([1, 2, 3], [1, 2, 3]) == 3
    assert script.equal_start([1, 2, 3], [1, 5, 3]) == 1
    assert script.equal_start([4], [5]) == 0


def make_environment(root, name, module, packages):
    site = root / name / "lib" / "python3.11" / "site-packages"
    (site / module).mkdir(parents=True)
    (site / module / "engine.py").write_text("one = 1\n\ntwo = 2\n")
    (site / module / "tests").mkdir()
    (site / module / "tests" / "test_engine.py").write_text("three = 3\n")
    (site / module / "kernel.cpp").write_text("int four;\n")
    for package, (folder, count) in packages.items():
        (site / folder).mkdir(exist_ok=True)
        (site / folder / f"{package}.bin").write_bytes(b"x" * count)
        info = site / f"{package}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.0\n")
        (info / "RECORD").write_text(f"{folder}/{package}.bin,,\n../../../bin/{package},,\n")


def test_size(script, places):
    packages = {"torch": ("torch", 1000), "nvidia-x": ("nvidia", 500), "other": ("other", 30)}
    for name, module in script.PACKAGES.items():
        if name != "sglang":
            make_environment(places.engines, name, module, packages)
    errors = []
    results = script.size(places, errors)["size"]
    assert [error["engine"] for error in errors] == ["sglang"]
    vllm = next(entry for entry in results if entry["engine"] == "vllm")
    assert vllm["bytes"] - vllm["bytes_without_cuda_and_pytorch"] == 1500
    assert (vllm["packages"], vllm["source_lines"]) == (3, 2)
    assert results[0]["engine"] == "crowdserve" and results[0]["source_lines"] > 1000
    assert script.versions(places)["vllm"] == {"torch": "1.0"}


def test_all_parts_and_report(script, client, places, fake_servers, monkeypatch, tmp_path):
    options = small_options(script, starts=1, warmup_runs=0, runs=1)
    for name, module in script.PACKAGES.items():
        make_environment(places.engines, name, module, {"torch": ("torch", 10)})

    def fake_worker(engine, places, work):
        worker = sys.modules["compare_worker"]
        return json.loads(json.dumps(worker.run(FakeEngine(), work)))

    monkeypatch.setattr(script, "run_worker", fake_worker)
    monkeypatch.setattr(script, "text_maker", lambda *arguments: new_text)
    results = {"environment": script.environment(places)}
    results["options"] = json.loads(json.dumps(script.asdict(options)))
    results |= script.compare(places, SpacedTokenizer(), (1000, 3000), options, list(script.PARTS))
    assert results["errors"] == []
    text = script.write_results(results, ["all"], tmp_path / "results").read_text()
    for title in ("Over HTTP", "In process", "deleted before", "kept from", "Size", "A crowd"):
        assert title in text
    assert text.count("--enforce-eager") == 2
    assert "Errors" not in text
    assert "CrowdServe 0, vLLM 0, SGLang 0." in text
    assert text.count(f"first {script.TEST_OUTPUT_TOKENS} tokens as greedy Hugging Face") == 3

    results["errors"] = [{"part": "http", "engine": "vllm", "error": "out of memory"}]
    assert "out of memory" in script.report(results)
