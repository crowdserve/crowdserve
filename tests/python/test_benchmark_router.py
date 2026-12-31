import json
import sys
import time
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from test_benchmark_multi_turn import ChatTokenizer
from test_router import run_router
from test_server import serve, wait_until

import crowdserve.tokenizer

FAKE_SERVER = """
import json, sys
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

def ok(request):
    return JSONResponse({"num_waiting": 0, "num_running": 0})

def chat(request):
    usage = {"prompt_tokens": 9, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
    events = [
        {"choices": [{"delta": {"content": sys.argv[2]}}], "usage": None},
        {"choices": [], "usage": usage},
    ]
    lines = [f"data: {json.dumps(event)}\\n\\n" for event in events] + ["data: [DONE]\\n\\n"]
    return StreamingResponse(iter(lines), media_type="text/event-stream")

routes = [Route("/health", ok), Route("/stats", ok)]
routes.append(Route("/v1/chat/completions", chat, methods=["POST"]))
uvicorn.run(Starlette(routes=routes), port=int(sys.argv[1]))
"""


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
    try:
        import benchmark_router

        yield benchmark_router
    finally:
        sys.path.pop(0)


def test_grid_on_the_tiny_model(script, tiny_checkpoint):
    options = script.Options(
        users=2,
        turns=2,
        max_tokens=16,
        warmup_runs=1,
        runs=1,
        system_tokens=40,
        user_tokens=10,
        mean_start_gap=0.0,
        mean_think_time=0.0,
    )
    launched = []

    @contextmanager
    def launch(policy, reply_caching):
        launched.append((policy, reply_caching))
        with (
            serve(tiny_checkpoint, reply_caching=reply_caching) as first,
            serve(tiny_checkpoint, reply_caching=reply_caching) as second,
            run_router(
                [f"http://127.0.0.1:{server.port}" for server in (first, second)], policy=policy
            ) as router,
        ):
            wait_until(lambda: all(r.healthy for r in router.app.state.router.replicas))
            yield f"http://127.0.0.1:{router.port}"

    cells = script.benchmark(launch, ChatTokenizer(), options, (1000, 3000))

    assert launched == [(cell["policy"], cell["reply_caching"]) for cell in cells]
    assert len(set(launched)) == 6
    for cell in cells:
        (run,) = cell["runs"]
        assert sum(run["requests_per_replica"].values()) == 4
        assert sum(run["routes"].values()) == 4
        assert set(run["time_to_first_token_p50_by_turn"]) == {"1", "2"}
        assert run["prompt_tokens"] == 2 * 50 + 2 * 76
    routes = {cell["policy"]: set(cell["runs"][0]["routes"]) for cell in cells}
    assert routes["round-robin"] == {"round-robin"}
    assert routes["least-loaded"] == {"load"}
    assert "prefix" in routes["prefix-aware"]
    assert cells[5]["runs"][0]["cached_share"] > 0


def make_turn(script, **changes):
    values = {"number": 1, "text": "", "replica": "0", "route": "prefix", "match_share": 0.8}
    values |= {"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 10}
    values |= {"time_to_first_token": 0.1}
    return script.Turn(**(values | changes))


def test_stale_rate_counts_only_prefix_routed_requests(script):
    turns = [
        make_turn(script),
        make_turn(script, cached_tokens=39),
        make_turn(script, cached_tokens=0, route="load", replica="1"),
        make_turn(script, cached_tokens=0, route="override", number=2),
    ]
    result = script.summarize_turns(turns, elapsed=2.0)
    assert result["stale_rate"] == 0.5
    assert result["output_tokens_per_second"] == 20
    assert result["cached_share"] == 79 / 400
    assert result["requests_per_replica"] == {"0": 3, "1": 1}
    assert script.summarize_turns(turns[2:], 1.0)["stale_rate"] is None


def test_conversation_ends_when_the_context_is_full(script, tiny_checkpoint):
    options = script.Options(users=1, turns=6, max_tokens=24)
    options.system_tokens, options.user_tokens = 40, 10
    options.mean_start_gap = options.mean_think_time = 0.0
    workload = script.make_workload(ChatTokenizer(), options, 0, (1000, 3000))
    with (
        serve(tiny_checkpoint, max_model_len=120) as server,
        run_router([f"http://127.0.0.1:{server.port}"]) as router,
    ):
        wait_until(lambda: router.request("/health")[0] == 200)
        url = f"http://127.0.0.1:{router.port}"
        turns = script.run_user(
            url, workload.system, workload.users[0], options, time.perf_counter()
        )
    assert 1 <= len(turns) < 6


def test_command_starts_and_stops_every_process(script, tmp_path, monkeypatch):
    commands = []

    def server_command(args, port, reply_caching):
        commands.append(original(args, port, reply_caching))
        return [sys.executable, "-c", FAKE_SERVER, str(port), "hello"]

    original = script.server_command
    monkeypatch.setattr(script, "server_command", server_command)
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(script, "POLICIES", ("prefix-aware",))
    monkeypatch.setattr(crowdserve.tokenizer, "Tokenizer", ChatTokenizer)
    command = "--model secret-path --device cpu --num-blocks 8 --users 1 --turns 2 --max-tokens 1"
    monkeypatch.setattr(script.time, "sleep", lambda seconds, sleep=time.sleep: sleep(seconds / 10))
    script.main(f"{command} --warmup-runs 0 --runs 1".split())

    assert len(commands) == 4
    assert ["--reply-caching" in command for command in commands] == [False, False, True, True]
    assert commands[0][-2:] == ["--num-blocks", "8"]
    (markdown,) = tmp_path.glob("*.md")
    (data,) = tmp_path.glob("*.json")
    results = json.loads(data.read_text())
    assert results["replicas"] == 2
    assert results["cells"][0]["runs"][0]["requests_per_replica"] == {"0": 2}
    assert "| prefix-aware | on |" in markdown.read_text()
    assert "secret-path" not in data.read_text() + markdown.read_text()


def test_failed_start_shows_the_log_and_stops_the_others(script, monkeypatch):
    started = []

    def server_command(args, port, reply_caching):
        started.append(port)
        if len(started) == 2:
            return [sys.executable, "-c", "raise SystemExit('no such model')"]
        return [sys.executable, "-c", FAKE_SERVER, str(port), "hello"]

    monkeypatch.setattr(script, "server_command", server_command)
    with (
        pytest.raises(RuntimeError, match="no such model"),
        script.processes(Namespace(replicas=2), "prefix-aware", False),
    ):
        pass
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{started[0]}/health", trust_env=False)


def test_failures_are_not_hidden(script, monkeypatch):
    events = b'data: {"choices": [], "usage": null}\n\ndata: {"error": {"message": "broke"}}\n\n'
    for status, content, message in (
        (200, events, "broke"),
        (200, events[:38], "early"),
        (503, b"x", "503"),
    ):
        transport = httpx.MockTransport(
            lambda request, status=status, content=content: httpx.Response(status, content=content)
        )
        with (
            httpx.Client(base_url="http://test", transport=transport) as client,
            pytest.raises(RuntimeError, match=message),
        ):
            script.run_turn(client, [], 1, script.Options())
