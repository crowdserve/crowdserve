"""The HTTP client of `compare_engines.py`, and a crowd of clients in several processes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import multiprocessing
import socket
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

MODEL_NAME = "qwen"
REQUEST_TIMEOUT_SECONDS = 600
CLIENT_PROCESSES = 4
HEAD_START_SECONDS = 1.0
PROCESS_START_TIMEOUT_SECONDS = 120


@dataclass
class Record:
    submitted: float
    first: float
    last: float
    prompt_tokens: int
    completion_tokens: int
    text: str
    gaps: list[float] = field(default_factory=list)


class NotReady(Exception):
    """The server does not accept requests yet."""


async def read_events(reader: asyncio.StreamReader) -> Iterator[str]:
    """The `data:` lines of a chunked event stream, whatever pieces they arrive in."""
    rest = b""
    while size := int((await reader.readline()).split(b";")[0], 16):
        rest += await reader.readexactly(size)
        await reader.readexactly(2)
        *lines, rest = rest.split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield line[5:].strip().decode()


async def complete(
    port: int,
    prompt: str,
    output_tokens: int,
    ignore_eos: bool = True,
    leave_after: int | None = None,
) -> Record:
    """Sends a request and reads the reply. `gaps` are the times between two pieces of text.

    With `leave_after`, the client closes the connection after that many pieces.
    """
    body = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "max_tokens": output_tokens,
        "temperature": 0,
        "repetition_penalty": 1.0,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    content = json.dumps(body).encode()
    head = (
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(content)}\r\nConnection: close\r\n\r\n"
    )
    submitted = time.perf_counter()
    first = first_text = last_text = last = usage = None
    texts, gaps = [], []
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=2**22)
    except OSError as error:
        raise NotReady(str(error)) from error
    try:
        writer.write(head.encode() + content)
        await writer.drain()
        status_line = await reader.readline()
        headers = (await reader.readuntil(b"\r\n\r\n")).lower()
        status = status_line.split()[1]
        if status != b"200":
            kind = NotReady if status == b"503" else RuntimeError
            raise kind(f"{status_line!r} {(await reader.read())[:500]!r}")
        if b"transfer-encoding: chunked" not in headers:
            raise RuntimeError(f"expected a chunked response, got {headers!r}")
        async for data in read_events(reader):
            now = time.perf_counter()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"the server reported an error: {data}")
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                first, last = first or now, now
                if choice["text"]:
                    if last_text is not None:
                        gaps.append(now - last_text)
                    first_text, last_text = first_text or now, now
                    texts.append(choice["text"])
            if leave_after is not None and len(texts) >= leave_after:
                return Record(submitted, first_text, last, 0, len(texts), "".join(texts), gaps)
    except (ConnectionError, asyncio.IncompleteReadError, IndexError) as error:
        raise NotReady(repr(error)) from error
    finally:
        writer.close()
    if first is None or usage is None:
        raise RuntimeError(f"the reply has no choices or no usage: {usage}")
    counts = usage["prompt_tokens"], usage["completion_tokens"]
    return Record(submitted, first_text or first, last, *counts, "".join(texts), gaps)


async def run_clients(port: int, clients: list[list[str]], output_tokens: int) -> list[Record]:
    async def client(prompts: list[str]) -> list[Record]:
        return [await complete(port, prompt, output_tokens) for prompt in prompts]

    async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
        results = await asyncio.gather(*(client(prompts) for prompts in clients))
    return [record for records in results for record in records]


def send_share(
    port: int, share: list[tuple[float, str]], start: float, output_tokens: int
) -> list[Record]:
    """One process: a request for each (delay, prompt), sent `delay` seconds after `start`."""

    async def client(delay: float, prompt: str) -> Record:
        await asyncio.sleep(start + delay - time.perf_counter())
        return await complete(port, prompt, output_tokens)

    async def send() -> list[Record]:
        async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
            return await asyncio.gather(*(client(delay, prompt) for delay, prompt in share))

    if time.perf_counter() > start:
        raise RuntimeError("a client process was not ready when the crowd started")
    return asyncio.run(send())


def run_crowd(
    pool: ProcessPoolExecutor, port: int, arrivals: list[tuple[float, str]], output_tokens: int
) -> list[Record]:
    """All processes read the same clock (CLOCK_MONOTONIC on Linux), so they start together."""
    start = time.perf_counter() + HEAD_START_SECONDS
    shares = [arrivals[number::CLIENT_PROCESSES] for number in range(CLIENT_PROCESSES)]
    work = [pool.submit(send_share, port, share, start, output_tokens) for share in shares]
    return [record for part in work for record in part.result()]


@contextlib.contextmanager
def client_processes() -> Iterator[ProcessPoolExecutor]:
    """If one of the processes dies, `run_crowd` raises an error instead of waiting for it."""
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(CLIENT_PROCESSES + 1)
    with ProcessPoolExecutor(CLIENT_PROCESSES, context, ready.wait) as pool:
        for _ in range(CLIENT_PROCESSES):
            pool.submit(time.perf_counter)
        ready.wait(PROCESS_START_TIMEOUT_SECONDS)
        yield pool


def _chunk(event: str) -> bytes:
    data = f"data: {event}\n\n".encode()
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def _stand_in(port: int, prompt_tokens: int, ready) -> None:
    async def reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).lower()
        length = int(head.split(b"content-length:")[1].split(b"\r\n")[0])
        count = json.loads(await reader.readexactly(length))["max_tokens"]
        choice = {"index": 0, "text": " word", "logprobs": None, "finish_reason": None}
        event = {"id": "cmpl-0", "object": "text_completion", "created": 0, "model": MODEL_NAME}
        token = _chunk(json.dumps(event | {"choices": [choice]}))
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": count}
        end = _chunk(json.dumps(event | {"choices": [], "usage": usage})) + _chunk("[DONE]")
        writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        for _ in range(count):
            writer.write(token)
            await writer.drain()
            await asyncio.sleep(0)
        writer.write(end + b"0\r\n\r\n")
        await writer.drain()
        writer.close()

    async def serve() -> None:
        server = await asyncio.start_server(reply, "127.0.0.1", port, backlog=1024, reuse_port=True)
        ready.wait()
        await server.serve_forever()

    asyncio.run(serve())


@contextlib.contextmanager
def stand_in_server(prompt_tokens: int) -> Iterator[int]:
    """Sends every token as its own event without computing anything, to time the clients alone."""
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(CLIENT_PROCESSES + 1)
    with socket.socket() as reserved:
        reserved.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        servers = [
            context.Process(target=_stand_in, args=(port, prompt_tokens, ready), daemon=True)
            for _ in range(CLIENT_PROCESSES)
        ]
        for process in servers:
            process.start()
        try:
            ready.wait(PROCESS_START_TIMEOUT_SECONDS)
            yield port
        finally:
            for process in servers:
                process.terminate()
                process.join()
