import asyncio
import http.client
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import openai
import pytest
import uvicorn
from test_engine import make_engine
from test_generation import IdTokenizer
from test_runtime_scheduler import STATS_KEYS
from test_sampling import replace_sampling

import crowdserve.engine as engine_module
from crowdserve.config import EngineConfig
from crowdserve.engine import RequestOutput, generate
from crowdserve.sampling import SamplingParams
from crowdserve.server import (
    ApiRequest,
    _Disconnected,
    _Outbox,
    _Reply,
    _stream,
    create_app,
    main,
    parse_args,
)

TIMEOUT = 30
PROMPT = "1000 1001 1002 1003 1004"


class ChatIdTokenizer(IdTokenizer):
    def apply_chat(self, messages):
        return self.encode(" ".join(message["content"] for message in messages))


class RunningServer:
    def __init__(self, port, app, engines):
        self.port = port
        self.app = app
        self.engines = engines
        self.client = openai.OpenAI(
            base_url=f"http://127.0.0.1:{port}/v1", api_key="unused", max_retries=0, timeout=TIMEOUT
        )

    def request(self, path, body=None, raw=None):
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return response.status, response.headers, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read().decode()

    def json(self, path, body=None, raw=None):
        status, _, text = self.request(path, body, raw)
        return status, json.loads(text)

    def open_request(self, body, path="/v1/completions"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=TIMEOUT)
        connection.request("POST", path, json.dumps(body))
        return connection

    def wait_for_stats(self, **expected):
        def matches():
            stats = self.json("/stats")[1]
            return all(stats.get(key) == value for key, value in expected.items())

        wait_until(matches)


def wait_until(condition):
    deadline = time.monotonic() + TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@contextmanager
def serve(tiny_checkpoint, gate=None, **engine_options):
    engine_options.setdefault("max_num_seqs", 8)
    engines = []

    def load_engine(config):
        if gate is not None:
            assert gate.wait(TIMEOUT)
        engines.append(make_engine(tiny_checkpoint, **engine_options))
        return engines[0]

    config = EngineConfig(
        model_path=str(tiny_checkpoint),
        model_id="tiny",
        device="cpu",
        num_blocks=256,
        max_model_len=engine_options.get("max_model_len", 4096),
    )
    app = create_app(config, load_engine, lambda config: ChatIdTokenizer())
    server = uvicorn.Server(
        uvicorn.Config(app, port=0, log_level="warning", timeout_graceful_shutdown=2)
    )
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        wait_until(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        running = RunningServer(port, app, engines)
        if gate is None:
            wait_until(lambda: running.request("/health")[0] == 200)
        yield running
    finally:
        if gate is not None:
            gate.set()
        server.should_exit = True
        thread.join(TIMEOUT)
        assert not thread.is_alive()


@pytest.fixture(scope="module")
def server(tiny_checkpoint):
    with serve(tiny_checkpoint) as running:
        yield running


@pytest.fixture(scope="module")
def expected(tiny_checkpoint):
    return generate(
        make_engine(tiny_checkpoint), [PROMPT], SamplingParams(temperature=0, max_tokens=12)
    )[0]


def events(text):
    assert text.endswith("\n\n")
    return [part.removeprefix("data: ") for part in text.strip().split("\n\n")]


def test_completion(server, expected):
    reply = server.client.completions.create(
        model="my-model", prompt=PROMPT, max_tokens=12, temperature=0
    )

    assert reply.id.startswith("cmpl-")
    assert reply.object == "text_completion"
    assert reply.model == "my-model"
    assert abs(reply.created - time.time()) < TIMEOUT
    assert reply.choices[0].text == expected
    assert reply.choices[0].finish_reason == "length"
    assert reply.usage.model_dump(exclude_none=True) == {
        "prompt_tokens": 5,
        "completion_tokens": 12,
        "total_tokens": 17,
        "prompt_tokens_details": {"cached_tokens": 0},
    }


def test_streamed_completion(server, expected):
    chunks = list(
        server.client.completions.create(
            model="m", prompt=PROMPT, max_tokens=12, temperature=0, stream=True
        )
    )

    assert 2 <= len(chunks) <= 13
    assert "".join(chunk.choices[0].text for chunk in chunks) == expected
    assert {chunk.choices[0].finish_reason for chunk in chunks[:-1]} == {None}
    assert chunks[-1].choices[0].finish_reason == "length"
    assert chunks[-1].choices[0].text == ""
    assert len({(chunk.id, chunk.created) for chunk in chunks}) == 1


def test_chat(server, expected):
    messages = [
        {"role": "system", "content": "1000 1001"},
        {"role": "user", "content": "1002 1003 1004"},
    ]
    reply = server.client.chat.completions.create(
        model="m", messages=messages, max_completion_tokens=12, max_tokens=3, temperature=0
    )

    assert reply.id.startswith("chatcmpl-")
    assert reply.object == "chat.completion"
    assert reply.choices[0].message.role == "assistant"
    assert reply.choices[0].message.content == expected
    assert reply.usage.completion_tokens == 12


def test_streamed_chat_with_usage(server, expected):
    chunks = list(
        server.client.chat.completions.create(
            model="m",
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=12,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
    )

    assert chunks[0].object == "chat.completion.chunk"
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[0].choices[0].delta.content == ""
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks[:-1]) == expected
    assert chunks[-2].choices[0].finish_reason == "length"
    assert chunks[-1].choices == []
    assert chunks[-1].usage.total_tokens == 17
    assert all(chunk.usage is None for chunk in chunks[:-1])


def test_cached_tokens_are_reported(server):
    prompt = " ".join(map(str, range(5000, 5040)))
    options = {"model": "m", "max_tokens": 2, "temperature": 0}
    first = server.client.completions.create(prompt=prompt, **options)
    *_, last = server.client.completions.create(
        prompt=prompt, stream=True, stream_options={"include_usage": True}, **options
    )
    assert first.usage.prompt_tokens_details.cached_tokens == 0
    assert last.usage.prompt_tokens_details.cached_tokens == 32


def test_stream_format(server):
    body = {"prompt": PROMPT, "max_tokens": 2, "temperature": 0, "stream": True}
    status, headers, text = server.request("/v1/completions", body)
    parts = events(text)

    assert status == 200
    assert headers["content-type"].startswith("text/event-stream")
    assert headers["cache-control"] == "no-cache"
    assert parts[-1] == "[DONE]"
    assert json.loads(parts[0])["model"] == "tiny"
    assert all("usage" not in json.loads(part) for part in parts[:-1])


def test_stop_string(server, expected):
    stop = expected.split()[4]
    reply = server.client.completions.create(
        model="m", prompt=PROMPT, max_tokens=12, temperature=0, stop=stop
    )
    assert reply.choices[0].text == expected[: expected.index(stop)]
    assert reply.choices[0].finish_reason == "stop"


def test_seeded_sampling_is_reproducible(server):
    texts = {
        server.client.completions.create(
            model="m", prompt=PROMPT, max_tokens=8, seed=5, extra_body={"top_k": 50}
        )
        .choices[0]
        .text
        for _ in range(2)
    }
    assert len(texts) == 1


def test_ignore_eos(server, monkeypatch):
    replace_sampling(monkeypatch, lambda logits, params, generator: 151645)
    options = {"model": "m", "prompt": PROMPT, "max_tokens": 5}
    normal = server.client.completions.create(**options)
    ignoring = server.client.completions.create(**options, extra_body={"ignore_eos": True})
    assert normal.choices[0].finish_reason == "stop"
    assert ignoring.choices[0].finish_reason == "length"
    assert ignoring.usage.completion_tokens == 5


def test_concurrent_requests(server, tiny_checkpoint):
    prompts = [" ".join(map(str, range(1000 + 40 * i, 1003 + 42 * i))) for i in range(16)]
    params = SamplingParams(temperature=0, max_tokens=8)
    expected = generate(make_engine(tiny_checkpoint), prompts, params)

    def complete(item):
        index, prompt = item
        options = {"model": "m", "prompt": prompt, "max_tokens": 8, "temperature": 0}
        if index % 2:
            stream = server.client.completions.create(**options, stream=True)
            return "".join(chunk.choices[0].text for chunk in stream)
        return server.client.completions.create(**options).choices[0].text

    with ThreadPoolExecutor(16) as pool:
        assert list(pool.map(complete, enumerate(prompts))) == expected


def test_equal_and_different_requests_at_once(server, tiny_checkpoint):
    prompts = [PROMPT] * 32 + [f"{PROMPT} {i}" for i in range(8)] + [PROMPT] * 32
    params = SamplingParams(temperature=0, max_tokens=30)
    texts = generate(make_engine(tiny_checkpoint, max_num_seqs=8), sorted(set(prompts)), params)
    expected = dict(zip(sorted(set(prompts)), texts, strict=True))
    before = server.json("/stats")[1]["shared_requests"]

    def complete(item):
        index, prompt = item
        length = 30 - index % 3
        options = {"model": "m", "prompt": prompt, "max_tokens": length, "temperature": 0}
        if index % 4:
            stream = server.client.completions.create(**options, stream=True)
            return length, "".join(chunk.choices[0].text for chunk in stream)
        return length, server.client.completions.create(**options).choices[0].text

    with ThreadPoolExecutor(len(prompts)) as pool:
        replies = list(pool.map(complete, enumerate(prompts)))

    for prompt, (length, text) in zip(prompts, replies, strict=True):
        assert text.split() == expected[prompt].split()[:length]
    assert server.json("/stats")[1]["shared_requests"] > before


def output(text, finished=False):
    return RequestOutput(0, [7], text, finished, "length" if finished else None, 5, 3, 0)


def streamed(first, *waiting, usage=False):
    aborted = []

    async def collect():
        results = asyncio.Queue()
        for result in waiting:
            results.put_nowait(result)
        request = ApiRequest(False, "m", PROMPT, [], SamplingParams(), True, usage)
        handle = SimpleNamespace(abort=lambda: aborted.append(True))
        watcher = asyncio.create_task(asyncio.sleep(TIMEOUT))
        reply = _Reply(request, 0)
        return [event async for event in _stream(reply, first, results, handle, watcher)]

    sent = asyncio.run(asyncio.wait_for(collect(), TIMEOUT))
    parts = [part for event in sent for part in events(event)]
    assert aborted == [True]
    return parts


def test_text_that_waits_together_is_one_event():
    parts = streamed(output("a"), output("b"), output(""), output("c", finished=True), usage=True)
    assert parts[-1] == "[DONE]"
    first, second, last, usage = map(json.loads, parts[:-1])
    assert [part["choices"][0]["text"] for part in (first, second, last)] == ["a", "bc", ""]
    assert last["choices"][0]["finish_reason"] == "length"
    assert usage["usage"]["completion_tokens"] == 3


def test_text_before_an_engine_failure_is_sent():
    first, second, error = map(
        json.loads, streamed(output("a"), output("b"), RuntimeError("broken"))
    )
    assert [part["choices"][0]["text"] for part in (first, second)] == ["a", "b"]
    assert error["error"]["code"] == "engine_failed"


def test_nothing_is_sent_after_a_disconnect():
    parts = streamed(output("a"), output("b"), _Disconnected(), output("c"))
    assert [json.loads(part)["choices"][0]["text"] for part in parts] == ["a"]


def test_outbox_wakes_the_loop_once_and_keeps_the_order():
    calls = []
    outbox = _Outbox(SimpleNamespace(call_soon_threadsafe=calls.append))
    queues = [asyncio.Queue(), asyncio.Queue()]
    for number in range(6):
        outbox.put(queues[number % 2], number)
    assert len(calls) == 1
    calls[0]()
    assert [[q.get_nowait() for _ in range(3)] for q in queues] == [[0, 2, 4], [1, 3, 5]]
    outbox.put(queues[0], 6)
    assert len(calls) == 2


BAD_FIELDS = [
    ({"n": 2}, "unsupported_parameter"),
    ({"n": True}, "unsupported_parameter"),
    ({"logprobs": 1}, "unsupported_parameter"),
    ({"logprobs": 0}, "unsupported_parameter"),
    ({"tools": [{}]}, "unsupported_parameter"),
    ({"max_tokens": 0}, "invalid_value"),
    ({"max_tokens": 1.5}, "invalid_value"),
    ({"max_tokens": True}, "invalid_value"),
    ({"temperature": -1}, "invalid_value"),
    ({"temperature": "1"}, "invalid_value"),
    ({"temperature": 10**400}, "invalid_value"),
    ({"top_p": 0}, "invalid_value"),
    ({"top_p": 1.1}, "invalid_value"),
    ({"top_k": -2}, "invalid_value"),
    ({"stop": ""}, "invalid_value"),
    ({"stop": ["a"] * 5}, "invalid_value"),
    ({"stop": [1]}, "invalid_value"),
    ({"stop": {}}, "invalid_value"),
    ({"seed": 2**63}, "invalid_value"),
    ({"stream": 1}, "invalid_value"),
    ({"ignore_eos": 1}, "invalid_value"),
    ({"stream_options": 1}, "invalid_value"),
    ({"stream_options": {"include_usage": 1}}, "invalid_value"),
    ({"model": 3}, "invalid_value"),
    ({"model": "\ud800"}, "invalid_value"),
]


@pytest.mark.parametrize(("fields", "code"), BAD_FIELDS)
def test_bad_fields(server, fields, code):
    for path, base in (
        ("/v1/completions", {"prompt": PROMPT}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": PROMPT}]}),
    ):
        status, body = server.json(path, base | fields)
        assert status == 400
        assert set(body) == {"error"}
        assert set(body["error"]) == {"message", "type", "code"}
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["code"] == code


def test_the_model_decides_the_default_sampling(tiny_checkpoint, tmp_path, monkeypatch):
    seen = []

    def record(logits, params, generator):
        seen.append((params.temperature, params.top_p, params.top_k))
        return 7

    replace_sampling(monkeypatch, record)
    model = shutil.copytree(tiny_checkpoint, tmp_path / "model")
    recommended = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    (model / "generation_config.json").write_text(json.dumps(recommended))

    with serve(model) as running:
        for fields in ({}, {"temperature": 0}, {"temperature": None, "top_p": 1, "top_k": -1}):
            body = {"prompt": PROMPT, "max_tokens": 1} | fields
            assert running.json("/v1/completions", body)[0] == 200
    assert seen == [(0.7, 0.8, 20), (0, 0.8, 20), (0.7, 1, -1)]


BAD_BODIES = [
    ("/v1/completions", {}, "missing_field"),
    ("/v1/completions", {"prompt": None}, "missing_field"),
    ("/v1/completions", {"prompt": [PROMPT]}, "unsupported_parameter"),
    ("/v1/completions", {"prompt": ""}, "invalid_value"),
    ("/v1/completions", {"prompt": " "}, "invalid_value"),
    ("/v1/completions", {"prompt": 5}, "invalid_value"),
    ("/v1/completions", {"prompt": "7 " * 4096}, "context_length_exceeded"),
    ("/v1/completions", {"prompt": "7 " * 4096, "stream": True}, "context_length_exceeded"),
    ("/v1/completions", [], "invalid_json"),
    ("/v1/chat/completions", {}, "missing_field"),
    ("/v1/chat/completions", {"messages": []}, "invalid_value"),
    ("/v1/chat/completions", {"messages": ["hi"]}, "invalid_value"),
    ("/v1/chat/completions", {"messages": [{"role": "tool", "content": "1"}]}, "invalid_value"),
    ("/v1/chat/completions", {"messages": [{"role": "user"}]}, "invalid_value"),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": [1]}]}, "invalid_value"),
    (
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "1"}], "max_completion_tokens": 0},
        "invalid_value",
    ),
]


@pytest.mark.parametrize(("path", "body", "code"), BAD_BODIES)
def test_bad_bodies(server, path, body, code):
    status, reply = server.json(path, body)
    assert (status, reply["error"]["code"]) == (400, code)


@pytest.mark.parametrize("raw", [b"", b"{", b"\xff", b'{"prompt": "1", "temperature": NaN}'])
def test_invalid_json(server, raw):
    status, reply = server.json("/v1/completions", raw=raw)
    assert (status, reply["error"]["code"]) == (400, "invalid_json")


def test_null_and_unknown_fields_are_ignored(server, expected):
    body = {"prompt": PROMPT, "max_tokens": 12, "temperature": 0}
    body |= dict.fromkeys(["n", "stop", "seed", "tools", "logprobs", "stream", "top_p", "model"])
    status, reply = server.json("/v1/completions", body | {"unknown": 1})
    assert status == 200
    assert reply["choices"][0]["text"] == expected


@pytest.mark.parametrize("stream", [False, True])
def test_request_larger_than_the_pool(tiny_checkpoint, stream):
    with serve(tiny_checkpoint, num_blocks=2) as server:
        body = {"prompt": PROMPT, "max_tokens": 100, "stream": stream}
        status, reply = server.json("/v1/completions", body)
        assert (status, reply["error"]["code"]) == (400, "context_length_exceeded")
        assert server.request("/health")[0] == 200


def test_stats_and_health(server):
    status, stats = server.json("/stats")
    assert status == 200
    assert set(stats) == STATS_KEYS | {"shared_requests", "shared_tokens"}
    assert server.json("/health") == (200, {"status": "ok"})


@pytest.fixture
def never_stop(monkeypatch):
    replace_sampling(monkeypatch, lambda logits, params, generator: 7)


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_releases_running_and_queued_requests(tiny_checkpoint, never_stop, stream):
    body = {"prompt": PROMPT, "max_tokens": 3000, "stream": stream}
    with serve(tiny_checkpoint, max_num_seqs=1) as server:
        running = server.open_request(body)
        server.wait_for_stats(num_running=1)
        if stream:
            response = running.getresponse()
            assert response.readline().startswith(b"data: ")
        queued = server.open_request(body)
        server.wait_for_stats(num_running=1, num_waiting=1)

        queued.sock.close()
        queued.close()
        server.wait_for_stats(num_running=1, num_waiting=0)

        if stream:
            response.close()
        running.close()
        server.wait_for_stats(num_running=0, num_waiting=0, active_blocks=0)


def test_one_client_that_leaves_does_not_disturb_the_others(tiny_checkpoint, never_stop):
    body = {"prompt": PROMPT, "max_tokens": 400, "temperature": 0, "stream": True}
    with serve(tiny_checkpoint, max_num_seqs=1) as server, ThreadPoolExecutor(3) as pool:
        leaving = server.open_request(body | {"max_tokens": 4000})
        response = leaving.getresponse()
        assert response.readline().startswith(b"data: ")
        others = [pool.submit(server.request, "/v1/completions", body) for _ in range(3)]
        server.wait_for_stats(shared_requests=3, num_running=1)
        response.close()
        leaving.close()

        for other in others:
            parts = [json.loads(part) for part in events(other.result(TIMEOUT)[2])[:-1]]
            assert "".join(part["choices"][0]["text"] for part in parts).split() == ["7"] * 400
        server.wait_for_stats(num_running=0, num_waiting=0, active_blocks=0)


def test_loading_state(tiny_checkpoint):
    gate = threading.Event()
    with serve(tiny_checkpoint, gate=gate) as server:
        for path, body in (
            ("/health", None),
            ("/stats", None),
            ("/v1/completions", {"prompt": PROMPT}),
        ):
            status, reply = server.json(path, body)
            assert (status, reply["error"]["code"]) == (503, "engine_loading")
            assert reply["error"]["type"] == "server_error"
        gate.set()
        wait_until(lambda: server.request("/health")[0] == 200)


def test_engine_failure(tiny_checkpoint, monkeypatch):
    calls = 0

    def fail_later(logits, params, generator):
        nonlocal calls
        calls += 1
        if calls > 3:
            raise RuntimeError("broken")
        return 7

    replace_sampling(monkeypatch, fail_later)
    with serve(tiny_checkpoint) as server:
        body = {"prompt": PROMPT, "max_tokens": 50, "stream": True}
        status, _, text = server.request("/v1/completions", body)
        parts = [json.loads(part) for part in events(text)]
        assert status == 200
        assert "".join(part["choices"][0]["text"] for part in parts[:-1]) == "7 7 7"
        assert parts[-1]["error"]["code"] == "engine_failed"

        for path, payload in (("/health", None), ("/v1/completions", {"prompt": PROMPT})):
            status, reply = server.json(path, payload)
            assert (status, reply["error"]["code"]) == (503, "engine_failed")


def test_engine_failure_before_the_first_result(tiny_checkpoint, monkeypatch):
    def fail(logits, params, generator):
        raise RuntimeError("broken")

    replace_sampling(monkeypatch, fail)
    with serve(tiny_checkpoint) as server:
        status, reply = server.json("/v1/completions", {"prompt": PROMPT, "stream": True})
        assert (status, reply["error"]["code"]) == (503, "engine_failed")


def test_unexpected_error_is_a_500(server, monkeypatch):
    def broken(text):
        raise KeyError("tokenizer")

    monkeypatch.setattr(server.app.state.server.tokenizer, "encode", broken)
    status, reply = server.json("/v1/completions", {"prompt": PROMPT})
    assert (status, reply["error"]["code"]) == (500, "internal_error")


def test_shutdown_ends_open_streams(tiny_checkpoint, never_stop):
    with serve(tiny_checkpoint) as server:
        connection = server.open_request({"prompt": PROMPT, "max_tokens": 4000, "stream": True})
        assert connection.getresponse().readline().startswith(b"data: ")
    assert server.engines[0].stats()["active_blocks"] == 0
    connection.close()


def test_flags():
    config, host, port = parse_args(["--model", "path", "--device", "cpu", "--num-blocks", "9"])
    assert (config.model_path, config.device, config.num_blocks) == ("path", "cpu", 9)
    assert (host, port, config.enable_prefix_caching) == ("127.0.0.1", 8000, True)

    config, host, port = parse_args(
        [
            "--model",
            "p",
            "--host",
            "0.0.0.0",
            "--port",
            "1",
            "--device",
            "cuda",
            "--gpu-memory-fraction",
            "0.4",
            "--max-model-len",
            "64",
            "--max-num-seqs",
            "3",
            "--max-num-batched-tokens",
            "128",
            "--no-prefix-caching",
        ]
    )
    assert (host, port) == ("0.0.0.0", 1)
    assert (config.gpu_memory_fraction, config.max_model_len) == (0.4, 64)
    assert (config.max_num_seqs, config.max_num_batched_tokens) == (3, 128)
    assert not config.enable_prefix_caching
    assert not config.enable_reply_caching
    assert parse_args(["--model", "p", "--reply-caching"])[0].enable_reply_caching
    assert config.enable_cuda_graphs
    assert not parse_args(["--model", "p", "--no-cuda-graphs"])[0].enable_cuda_graphs
    assert not config.enable_shared_replies
    assert parse_args(["--model", "p", "--shared-replies"])[0].enable_shared_replies


@pytest.mark.parametrize(
    "argv",
    [
        ["--port", "x"],
        ["--max-num-seqs", "0"],
        ["--model", "p", "--no-prefix-caching", "--reply-caching"],
    ],
)
def test_bad_flags(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


def test_flags_that_can_be_left_out():
    config, _, _ = parse_args(["--device", "cpu", "--max-model-len", "100"])
    assert config.model_path == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config.num_blocks == 2 * 7


def test_start_without_a_gpu_or_a_model(monkeypatch, capsys):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert main(["--model", "p"], prog="crowdserve serve") == 2
    assert capsys.readouterr().err.startswith("crowdserve serve: error: no CUDA GPU was found")
    assert main(["--model", "./p", "--device", "cpu"]) == 2
    assert "the folder ./p does not exist" in capsys.readouterr().err


def test_failed_load_exits_with_1(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "crowdserve.server", "--model", str(tmp_path)]
    command += ["--device", "cpu", "--num-blocks", "8", "--port", str(port)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 1
    assert "Loading the engine failed" in result.stderr


@pytest.mark.hf_weights
def test_real_model_chat(weights_dir):
    config = EngineConfig(model_path=str(weights_dir), device="cpu", num_blocks=64)
    server = uvicorn.Server(uvicorn.Config(create_app(config), port=0, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        wait_until(lambda: server.started)
        running = RunningServer(server.servers[0].sockets[0].getsockname()[1], None, [])
        wait_until(lambda: running.request("/health")[0] == 200)
        reply = running.client.chat.completions.create(
            model="qwen",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            max_tokens=32,
            temperature=0,
        )
        assert "Paris" in reply.choices[0].message.content
    finally:
        server.should_exit = True
        thread.join(TIMEOUT)


@pytest.mark.gpu
@pytest.mark.hf_weights
def test_two_engines_share_one_gpu(weights_dir):
    engines = [
        engine_module.LLMEngine(
            EngineConfig(model_path=str(weights_dir), device="cuda", gpu_memory_fraction=fraction)
        )
        for fraction in (0.4, 0.8)
    ]
    params = SamplingParams(temperature=0, max_tokens=8)
    texts = [generate(engine, ["The capital of France is"], params)[0] for engine in engines]
    assert texts[0] == texts[1]
