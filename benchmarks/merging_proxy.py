"""Merges equal requests in front of a server, which is the simple alternative to shared replies.

The first request goes to the server. Equal ones that arrive before its reply is complete get the
bytes that have come so far, and then the rest at the same time as everybody else. This works with
every engine. The proxy knows nothing about tokens, so requests that differ in anything, such as
`max_tokens`, are not equal. Only requests at temperature 0 are merged.

It is made for the clients of `compare_client.py`, which open a new connection for each request.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import multiprocessing
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from multiprocessing.connection import Connection

START_TIMEOUT_SECONDS = 60
CONTENT_LENGTH = re.compile(rb"\r\ncontent-length: *(\d+)", re.IGNORECASE)


@dataclass
class Reply:
    """A request that the server is working on, and all clients that wait for it."""

    received: list[bytes] = field(default_factory=list)
    clients: list[asyncio.StreamWriter] = field(default_factory=list)
    fetching: asyncio.Task | None = None


def is_greedy(body: bytes) -> bool:
    try:
        request = json.loads(body)
    except ValueError:
        return False
    return isinstance(request, dict) and request.get("temperature") == 0


class MergingProxy:
    def __init__(self, server_port: int) -> None:
        self.server_port = server_port
        self.replies: dict[object, Reply] = {}

    async def fetch(self, request: bytes, reply: Reply, key: object) -> None:
        """Copies the server's bytes to every client, until all of them have left."""
        writer = None
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", self.server_port)
            writer.write(request)
            while piece := await reader.read(2**16):
                reply.received.append(piece)
                present = [client for client in reply.clients if not client.is_closing()]
                for client in present:
                    client.write(piece)
                if not present:
                    break
        except OSError:
            pass
        finally:
            del self.replies[key]
            if writer is not None:
                writer.close()

    async def answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            head = await reader.readuntil(b"\r\n\r\n")
            length = CONTENT_LENGTH.search(head)
            body = await reader.readexactly(int(length[1])) if length else b""
            key = (head.split(b"\r\n")[0], body) if is_greedy(body) else object()
            reply = self.replies.get(key)
            if reply is None:
                reply = self.replies[key] = Reply()
                reply.fetching = asyncio.create_task(self.fetch(head + body, reply, key))
            writer.write(b"".join(reply.received))
            reply.clients.append(writer)
            await asyncio.wait([reply.fetching])
            await writer.drain()
        writer.close()


def _run(server_port: int, ready: Connection) -> None:
    async def serve() -> None:
        proxy = MergingProxy(server_port)
        server = await asyncio.start_server(proxy.answer, "127.0.0.1", 0, backlog=1024)
        ready.send(server.sockets[0].getsockname()[1])
        await server.serve_forever()

    asyncio.run(serve())


@contextlib.contextmanager
def merging_proxy(server_port: int) -> Iterator[int]:
    """Runs the proxy in a process of its own and gives its port."""
    context = multiprocessing.get_context("spawn")
    ready, other_end = context.Pipe(duplex=False)
    process = context.Process(target=_run, args=(server_port, other_end), daemon=True)
    process.start()
    try:
        if not ready.poll(START_TIMEOUT_SECONDS):
            raise RuntimeError("the proxy did not start")
        yield ready.recv()
    finally:
        process.terminate()
        process.join()
