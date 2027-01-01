import asyncio
import http.client
import json
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import openai
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from test_sampling import replace_sampling
from test_server import PROMPT, TIMEOUT, RunningServer, events, serve, wait_until

from crowdserve.router.app import create_app, match_text

COMPLETIONS = "/v1/completions"
SSE = "text/event-stream"


@contextmanager
def run_app(app):
    config = uvicorn.Config(
        app,
        port=0,
        log_level="critical",
        timeout_graceful_shutdown=1,
        date_header=False,
        server_header=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        wait_until(lambda: server.started)
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(TIMEOUT)
        assert not thread.is_alive()


class FakeReplica:
    def __init__(self):
        self.requests = []
        self.healthy = True
        self.load = 0
        self.answer = lambda request: JSONResponse({"answer": "ok"})
        self.app = Starlette(
            routes=[
                Route("/health", self.health),
                Route("/stats", self.stats),
                Route("/{path:path}", self.generate, methods=["POST"]),
            ]
        )

    async def health(self, request):
        return Response(status_code=200 if self.healthy else 503)

    async def stats(self, request):
        return JSONResponse({"num_waiting": self.load, "num_running": 0})

    async def generate(self, request):
        self.requests.append((request, await request.body()))
        return self.answer(request)


@contextmanager
def run_router(urls, **options):
    options = {"poll_interval": 0.05, "health_interval": 0.05} | options
    app = create_app(urls, **options)
    with run_app(app) as port:
        yield RunningServer(port, app, [])


@pytest.fixture
def fakes():
    first, second = FakeReplica(), FakeReplica()
    with run_app(first.app) as port_1, run_app(second.app) as port_2:
        first.url, second.url = f"http://127.0.0.1:{port_1}", f"http://127.0.0.1:{port_2}"
        yield first, second


@pytest.fixture
def router(fakes):
    with run_router([fake.url for fake in fakes]) as running:
        running.replicas = running.app.state.router.replicas
        wait_until(lambda: all(replica.healthy for replica in running.replicas))
        yield running


def stream_of(*pieces, fail=False):
    async def body():
        for piece in pieces:
            yield piece
            await asyncio.sleep(0.01)
        if fail:
            raise RuntimeError("replica broke")

    return lambda request: StreamingResponse(body(), media_type=SSE)


def test_request_and_response_pass_unchanged(fakes, router):
    fakes[0].answer = lambda request: Response(
        b"\x00raw", 418, headers={"x-mine": "yes", "connection": "x-hop", "x-hop": "no"}
    )
    raw = b'{"prompt":  "caf\xc3\xa9", "unknown": 1}'
    connection = http.client.HTTPConnection("127.0.0.1", router.port, timeout=TIMEOUT)
    connection.request("POST", f"{COMPLETIONS}?a=1&b=%20", raw, {"X-Custom": "Value", "TE": "x"})
    response = connection.getresponse()

    assert (response.status, response.read()) == (418, b"\x00raw")
    headers = {key.lower(): value for key, value in response.getheaders()}
    assert headers == {
        "x-mine": "yes",
        "content-length": "4",
        "x-crowdserve-replica": "0",
        "x-crowdserve-route": "load",
        "x-crowdserve-match": "0/4",
    }
    request, body = fakes[0].requests[0]
    assert body == raw
    assert (request.url.path, request.url.query) == (COMPLETIONS, "a=1&b=%20")
    assert request.headers["x-custom"] == "Value"
    assert request.headers["host"] == fakes[0].url.removeprefix("http://")
    assert not {"te", "accept", "user-agent"} & set(request.headers)


def test_second_turn_follows_the_first(fakes, router):
    messages = [{"role": "user", "content": "a long enough first question"}]
    path = "/v1/chat/completions"
    router.request(path, {"messages": messages})
    router.replicas[0].in_flight += 2
    messages += [{"role": "assistant", "content": "short"}, {"role": "user", "content": "more"}]
    _, headers, _ = router.request(path, {"messages": messages})

    first = "user: a long enough first question\n"
    assert headers["x-crowdserve-route"] == "prefix"
    length = len(first + "assistant: short\nuser: more\n")
    assert headers["x-crowdserve-match"] == f"{len(first)}/{length}"
    assert len(fakes[0].requests) == 2


def test_load_is_polled(fakes, router):
    fakes[0].load = 5
    wait_until(lambda: router.replicas[0].load == 5)
    assert router.request(COMPLETIONS, {"prompt": "x"})[1]["x-crowdserve-replica"] == "1"


def test_events_arrive_while_the_replica_still_writes(fakes, router):
    release = threading.Event()

    async def body():
        yield b"data: 1\n\n"
        while not release.is_set():
            await asyncio.sleep(0.01)
        yield b"data: 2\n\n"

    fakes[0].answer = lambda request: StreamingResponse(body(), media_type=SSE)
    response = router.open_request({"prompt": "x"}).getresponse()
    assert response.headers["x-crowdserve-replica"] == "0"
    assert response.readline() == b"data: 1\n"
    assert router.replicas[0].in_flight == 1
    release.set()
    assert response.read() == b"\ndata: 2\n\n"
    wait_until(lambda: router.replicas[0].in_flight == 0)


@pytest.mark.parametrize("unavailable", [502, 503])
@pytest.mark.parametrize("media_type", [SSE, "application/json"])
def test_retry_when_a_replica_is_unavailable(fakes, router, media_type, unavailable):
    fakes[0].answer = lambda request: Response(b"", unavailable, media_type=media_type)
    status, headers, text = router.request(COMPLETIONS, {"prompt": "x"})
    assert (status, json.loads(text)) == (200, {"answer": "ok"})
    assert (headers["x-crowdserve-replica"], headers["x-crowdserve-route"]) == ("1", "retry")
    assert [len(fake.requests) for fake in fakes] == [1, 1]
    assert [replica.in_flight for replica in router.replicas] == [0, 0]
    assert router.replicas[0].healthy


@pytest.mark.parametrize("media_type", [SSE, "application/json"])
def test_retry_after_a_connection_breaks_before_the_first_byte(fakes, router, media_type):
    async def broken():
        raise RuntimeError("replica broke")
        yield b""

    fakes[0].answer = lambda request: StreamingResponse(broken(), media_type=media_type)
    status, headers, _ = router.request(COMPLETIONS, {"prompt": "x"})
    assert (status, headers["x-crowdserve-route"]) == (200, "retry")


def test_a_plain_answer_that_breaks_in_the_middle_is_retried(fakes, router):
    async def broken():
        yield b'{"answer": '
        raise RuntimeError("replica broke")

    fakes[0].answer = lambda request: StreamingResponse(broken(), media_type="application/json")
    status, headers, text = router.request(COMPLETIONS, {"prompt": "x"})
    assert (status, json.loads(text)) == (200, {"answer": "ok"})
    assert headers["x-crowdserve-route"] == "retry"


def test_other_errors_are_not_retried(fakes, router):
    fakes[0].answer = lambda request: JSONResponse({"error": "bad"}, 400)
    status, headers, _ = router.request(COMPLETIONS, {"prompt": "x"})
    assert (status, headers["x-crowdserve-route"]) == (400, "load")
    assert len(fakes[1].requests) == 0


def test_both_replicas_refuse(fakes, router):
    for number, fake in enumerate(fakes):
        fake.answer = lambda request, number=number: JSONResponse({"from": number}, 503)
    status, headers, text = router.request(COMPLETIONS, {"prompt": "x"})
    assert (status, json.loads(text)) == (503, {"from": 1})
    assert headers["x-crowdserve-route"] == "retry"


def test_failure_in_the_middle_of_a_stream(fakes, router):
    fakes[0].answer = stream_of(b"data: 1\n\n", b'data: {"half', fail=True)
    status, _, text = router.request(COMPLETIONS, {"prompt": "x"})
    parts = events(text)
    assert status == 200
    assert (parts[0], parts[1]) == ("1", '{"half')
    error = json.loads(parts[-1])["error"]
    assert (error["type"], error["code"]) == ("server_error", "replica_failed")
    assert len(fakes[1].requests) == 0
    wait_until(lambda: router.replicas[0].in_flight == 0)


def closed_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_refused_connections(fakes):
    dead = f"http://127.0.0.1:{closed_port()}"
    with run_router([dead, fakes[0].url], health_interval=60) as router:
        replicas = router.app.state.router.replicas
        wait_until(lambda: replicas[1].healthy)
        replicas[0].check_passed()
        replicas[0].tree.insert("x")

        for _ in range(2):
            _, headers, _ = router.request(COMPLETIONS, {"prompt": "x"})
            assert (headers["x-crowdserve-replica"], headers["x-crowdserve-route"]) == (
                "1",
                "retry",
            )
        assert not replicas[0].healthy
        assert router.request(COMPLETIONS, {"prompt": "x"})[1]["x-crowdserve-route"] == "prefix"

        replicas[0].check_passed()
        replicas[1].check_failed()
        replicas[1].check_failed()
        status, body = router.json(COMPLETIONS, {"prompt": "x"})
        assert (status, body["error"]["code"]) == (502, "replica_failed")


def test_health_follows_the_replicas(fakes, router):
    assert router.json("/health") == (200, {"status": "ok"})
    router.request(COMPLETIONS, {"prompt": "remember me"})
    for fake in fakes:
        fake.healthy = False
    wait_until(lambda: not any(replica.healthy for replica in router.replicas))

    assert router.replicas[0].tree.size() == 0
    for path, body in (("/health", None), (COMPLETIONS, {"prompt": "x"})):
        status, reply = router.json(path, body)
        assert (status, reply["error"]["code"]) == (503, "no_healthy_replica")

    fakes[1].healthy = True
    wait_until(lambda: router.request("/health")[0] == 200)
    assert router.request(COMPLETIONS, {"prompt": "x"})[1]["x-crowdserve-replica"] == "1"


def test_running_stream_survives_failed_checks(fakes, router):
    release = threading.Event()

    async def body():
        yield b"data: 1\n\n"
        while not release.is_set():
            await asyncio.sleep(0.01)
        yield b"data: [DONE]\n\n"

    fakes[0].answer = lambda request: StreamingResponse(body(), media_type=SSE)
    response = router.open_request({"prompt": "x"}).getresponse()
    fakes[0].healthy = False
    wait_until(lambda: not router.replicas[0].healthy)
    release.set()
    assert events(response.read().decode()) == ["1", "[DONE]"]


@pytest.mark.parametrize("raw", [b"", b"{", b"[]", b'{"prompt": 5}', b"\xff"])
def test_unreadable_bodies_reach_a_replica(fakes, router, raw):
    status, headers, _ = router.request(COMPLETIONS, raw=raw)
    assert (status, headers["x-crowdserve-match"]) == (200, "0/0")
    assert fakes[0].requests[0][1] == raw
    assert router.replicas[0].tree.size() == 0


def test_match_text():
    chat = "/v1/chat/completions"
    messages = [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}]
    assert match_text(chat, json.dumps({"messages": messages}).encode()) == (
        "system: be nice\nuser: hi\n"
    )
    for messages in (None, 5, ["hi"], [{"role": "user"}], [{"role": "user", "content": [1]}]):
        assert match_text(chat, json.dumps({"messages": messages}).encode()) == ""
    assert match_text(COMPLETIONS, b'{"prompt": "hi"}') == "hi"
    assert match_text(COMPLETIONS, b'{"prompt": ["hi"]}') == ""


@pytest.mark.parametrize("started", [False, True])
def test_client_disconnect_reaches_the_replica(fakes, router, started):
    ended = threading.Event()

    async def body():
        try:
            if started:
                yield b"data: 1\n\n"
            await asyncio.sleep(TIMEOUT)
            yield b""
        finally:
            ended.set()

    fakes[0].answer = lambda request: StreamingResponse(body(), media_type=SSE)
    connection = router.open_request({"prompt": "x"})
    wait_until(lambda: router.replicas[0].in_flight == 1 and fakes[0].requests)
    if started:
        response = connection.getresponse()
        assert response.readline() == b"data: 1\n"
        response.close()
    else:
        connection.sock.close()
    connection.close()

    assert ended.wait(5)
    wait_until(lambda: router.replicas[0].in_flight == 0)
    assert len(fakes[1].requests) == 0


def test_more_requests_than_a_default_connection_pool(fakes):
    release = threading.Event()

    async def body():
        while not release.is_set():
            await asyncio.sleep(0.02)
        yield b"data: [DONE]\n\n"

    for fake in fakes:
        fake.answer = lambda request: StreamingResponse(body(), media_type=SSE)
    with run_router([fake.url for fake in fakes], poll_interval=60) as router:
        wait_until(lambda: all(r.healthy for r in router.app.state.router.replicas))
        connections = [router.open_request({"prompt": chr(0x4E00 + i)}) for i in range(130)]
        wait_until(lambda: sum(len(fake.requests) for fake in fakes) == 130)
        assert [len(fake.requests) for fake in fakes] == [65, 65]
        release.set()
        for connection in connections:
            assert connection.getresponse().read() == b"data: [DONE]\n\n"


@pytest.fixture(scope="module")
def real(tiny_checkpoint):
    with (
        serve(tiny_checkpoint, reply_caching=True) as first,
        serve(tiny_checkpoint, reply_caching=True) as second,
        run_router([f"http://127.0.0.1:{server.port}" for server in (first, second)]) as router,
    ):
        wait_until(lambda: all(r.healthy for r in router.app.state.router.replicas))
        router.servers = (first, second)
        yield router


def test_openai_client_through_the_router(real):
    options = {"model": "m", "prompt": PROMPT, "max_tokens": 12, "temperature": 0}
    direct = real.servers[0].client.completions.create(**options)
    routed = real.client.completions.create(**options)
    streamed = "".join(
        c.choices[0].text for c in real.client.completions.create(**options, stream=True)
    )
    assert direct.choices[0].text == routed.choices[0].text == streamed

    with pytest.raises(openai.BadRequestError) as error:
        real.client.completions.create(**(options | {"temperature": -1}))
    assert error.value.code == "invalid_value"


def test_conversation_stays_on_one_replica_and_reuses_its_cache(real):
    messages = [{"role": "user", "content": " ".join(map(str, range(4000, 4040)))}]
    replicas, cached = [], []
    for turn in range(3):
        raw = real.client.chat.completions.with_raw_response.create(
            model="m", messages=messages, max_tokens=16, temperature=0
        )
        reply = raw.parse()
        replicas.append(raw.headers["x-crowdserve-replica"])
        cached.append(reply.usage.prompt_tokens_details.cached_tokens)
        messages.append({"role": "assistant", "content": reply.choices[0].message.content})
        messages.append({"role": "user", "content": f"{6000 + turn} 6100"})

    assert len(set(replicas)) == 1
    assert raw.headers["x-crowdserve-route"] == "prefix"
    assert cached == [0, 48, 64]


def test_disconnect_frees_blocks_behind_the_router(tiny_checkpoint, monkeypatch):
    replace_sampling(monkeypatch, lambda logits, params, generator: 7)
    body = {"prompt": PROMPT, "max_tokens": 3000, "stream": True}
    with (
        serve(tiny_checkpoint, max_num_seqs=1) as server,
        run_router([f"http://127.0.0.1:{server.port}"]) as router,
    ):
        wait_until(lambda: router.request("/health")[0] == 200)
        running = router.open_request(body)
        response = running.getresponse()
        assert response.readline().startswith(b"data: ")
        queued = router.open_request(body)
        server.wait_for_stats(num_running=1, num_waiting=1)

        queued.sock.close()
        queued.close()
        server.wait_for_stats(num_running=1, num_waiting=0)
        response.close()
        running.close()
        server.wait_for_stats(num_running=0, num_waiting=0, active_blocks=0)


def test_requests_continue_when_a_server_stops(tiny_checkpoint):
    options = {"model": "m", "prompt": PROMPT, "max_tokens": 4, "temperature": 0}
    with serve(tiny_checkpoint) as second:
        with serve(tiny_checkpoint) as first:
            urls = [f"http://127.0.0.1:{server.port}" for server in (first, second)]
            context = run_router(urls, health_interval=0.5)
            router = context.__enter__()
            replicas = router.app.state.router.replicas
            wait_until(lambda: all(replica.healthy for replica in replicas))
            expected = router.client.completions.create(**options).choices[0].text
        try:
            for _ in range(5):
                raw = router.client.completions.with_raw_response.create(**options)
                assert raw.parse().choices[0].text == expected
                assert raw.headers["x-crowdserve-replica"] == "1"
            wait_until(lambda: not replicas[0].healthy)
        finally:
            context.__exit__(None, None, None)


def test_command_line(fakes):
    port = closed_port()
    command = [sys.executable, "-m", "crowdserve.router", "--replicas", fakes[0].url]
    process = subprocess.Popen(
        [*command, "--port", str(port), "--policy", "round-robin"], stderr=subprocess.DEVNULL
    )
    try:
        router = RunningServer(port, None, [])

        def ready():
            try:
                return router.request("/health")[0] == 200
            except OSError:
                time.sleep(0.05)
                return False

        wait_until(ready)
        _, headers, _ = router.request(COMPLETIONS, {"prompt": "x"})
        assert headers["x-crowdserve-route"] == "round-robin"
        assert headers.get_all("server") is None
    finally:
        process.terminate()
        process.wait(TIMEOUT)
