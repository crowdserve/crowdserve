import asyncio
import json
import sys
from pathlib import Path

import pytest
from test_benchmark_engine import load
from test_server import serve

PIECES = 6


@pytest.fixture(scope="module", autouse=True)
def modules():
    folder = str(Path(__file__).parents[2] / "benchmarks")
    sys.path.insert(0, folder)
    yield
    sys.path.remove(folder)


@pytest.fixture(scope="module")
def script():
    return load("merging_proxy")


class CountingServer:
    """Answers with its own number for the request, one piece every few milliseconds."""

    def __init__(self):
        self.bodies = []
        self.left_early = 0
        self.finished = 0

    async def answer(self, reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).lower()
        length = int(head.split(b"content-length:")[1].split(b"\r\n")[0])
        self.bodies.append(json.loads(await reader.readexactly(length)))
        number = len(self.bodies)
        writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
        try:
            for piece in range(PIECES):
                writer.write(f"[{number}:{piece}]".encode())
                await writer.drain()
                await asyncio.sleep(0.03)
        except ConnectionError:
            self.left_early += 1
        writer.close()
        self.finished += 1


async def ask(port, delay=0.0, leave=False, **body):
    await asyncio.sleep(delay)
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    content = json.dumps({"prompt": "a", "temperature": 0, "max_tokens": 5} | body).encode()
    writer.write(b"POST /x HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(content) + content)
    if leave:
        await reader.readuntil(b":0]")
        writer.transport.abort()
        return None
    text = await reader.read()
    writer.close()
    return text.decode().partition("\r\n\r\n")[2]


def with_proxy(script, *requests):
    """The replies to `requests`, and the server that gave them."""

    async def run():
        counting = CountingServer()
        async with await asyncio.start_server(counting.answer, "127.0.0.1", 0) as server:
            proxy = script.MergingProxy(server.sockets[0].getsockname()[1])
            async with await asyncio.start_server(proxy.answer, "127.0.0.1", 0) as front:
                port = front.sockets[0].getsockname()[1]
                replies = await asyncio.gather(*(ask(port, **request) for request in requests))
                async with asyncio.timeout(10):
                    while proxy.replies or counting.finished < len(counting.bodies):
                        await asyncio.sleep(0.01)
        return replies, counting

    return asyncio.run(run())


def complete_reply(number):
    return "".join(f"[{number}:{piece}]" for piece in range(PIECES))


def test_equal_requests_are_sent_once(script):
    replies, server = with_proxy(script, *[{}] * 20)
    assert replies == [complete_reply(1)] * 20
    assert len(server.bodies) == 1


def test_late_request_gets_the_beginning_too(script):
    replies, server = with_proxy(script, {}, {"delay": 0.08})
    assert replies == [complete_reply(1)] * 2
    assert len(server.bodies) == 1


def test_request_after_the_reply_is_sent_again(script):
    replies, _ = with_proxy(script, {}, {"delay": 0.4})
    assert replies == [complete_reply(1), complete_reply(2)]


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ({"prompt": "a"}, {"prompt": "b"}),
        ({"max_tokens": 5}, {"max_tokens": 6}),
        ({"temperature": 0.7}, {"temperature": 0.7}),
    ],
)
def test_other_requests_are_not_merged(script, one, other):
    replies, server = with_proxy(script, one, other)
    assert sorted(replies) == [complete_reply(1), complete_reply(2)]
    assert len(server.bodies) == 2


def test_others_stay_when_the_first_client_leaves(script):
    replies, server = with_proxy(script, {"leave": True}, {"delay": 0.01})
    assert replies == [None, complete_reply(1)]
    assert (len(server.bodies), server.left_early) == (1, 0)


def test_server_is_told_when_everybody_has_left(script):
    _, server = with_proxy(script, {"leave": True}, {"leave": True})
    assert (len(server.bodies), server.left_early) == (1, 1)


def test_clients_notice_a_server_that_is_not_there(script):
    client = load("compare_client")
    with script.merging_proxy(1) as port, pytest.raises(client.NotReady):
        asyncio.run(client.complete(port, "text", 3))


def test_with_the_engine(script, tiny_checkpoint):
    client = load("compare_client")
    lengths = [40, 40, 40, 25]

    async def crowd(port):
        return await asyncio.gather(*(client.complete(port, "1000 1001", n) for n in lengths))

    with serve(tiny_checkpoint, shared_replies=False) as running:
        directly = asyncio.run(crowd(running.port))
        before = running.json("/stats")[1]["prefix_cache_queries"]
        with script.merging_proxy(running.port) as port:
            merged = asyncio.run(crowd(port))
        assert running.json("/stats")[1]["prefix_cache_queries"] - before == 2
    assert [reply.text for reply in merged] == [reply.text for reply in directly]
    assert [reply.completion_tokens for reply in merged] == lengths
