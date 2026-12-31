"""Clients, metrics and GPU readings of the full benchmark suite (D-075)."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import multiprocessing
import random
import re
import statistics
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from benchmark_engine import percentile
from compare_client import CLIENT_PROCESSES, Record, complete

HEAD_START_SECONDS = 0.5
READY_TIMEOUT_SECONDS = 300
LIMITS = {"interactive": (0.5, 0.030), "relaxed": (2.0, 0.100)}


@dataclass(frozen=True)
class Request:
    prompt: str
    output_tokens: int
    ignore_eos: bool = True
    leave_after: int | None = None


@dataclass(frozen=True)
class Client:
    """Sends its requests one after another, the first one `delay` seconds after the start."""

    delay: float
    requests: tuple[Request, ...]


def remember(barrier: threading.Barrier) -> None:
    """Every client process keeps the barrier at which they wait for each other."""
    global together
    together = barrier


@contextlib.contextmanager
def client_pool() -> Iterator[ProcessPoolExecutor]:
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(CLIENT_PROCESSES)
    with ProcessPoolExecutor(CLIENT_PROCESSES, context, remember, (barrier,)) as pool:
        yield pool


def send_clients(port: int, clients: list[Client], seconds: float) -> list[list[Record | str]]:
    """One process: every client's replies. A failed request gives its error as text.

    All processes start together, however long the slowest one needs to get ready.
    """
    together.wait(READY_TIMEOUT_SECONDS)
    start = time.perf_counter() + HEAD_START_SECONDS

    async def reply(request: Request) -> Record | str:
        try:
            async with asyncio.timeout(start + seconds - time.perf_counter()):
                return await complete(
                    port,
                    request.prompt,
                    request.output_tokens,
                    request.ignore_eos,
                    request.leave_after,
                )
        except Exception as error:  # noqa: BLE001
            return repr(error)

    async def run(client: Client) -> list[Record | str]:
        await asyncio.sleep(start + client.delay - time.perf_counter())
        return [await reply(request) for request in client.requests]

    async def run_all() -> list[list[Record | str]]:
        return await asyncio.gather(*(run(client) for client in clients))

    return asyncio.run(run_all())


def run_load(
    pool: ProcessPoolExecutor, port: int, clients: list[Client], seconds: float = 600
) -> list[list[Record | str]]:
    """Every client's replies, in the order of `clients`. Requests end after `seconds`."""
    work = [
        pool.submit(send_clients, port, clients[number::CLIENT_PROCESSES], seconds)
        for number in range(CLIENT_PROCESSES)
    ]
    replies: list[list[Record | str]] = [[] for _ in clients]
    for number, part in enumerate(work):
        replies[number::CLIENT_PROCESSES] = part.result()
    everything = [reply for client in replies for reply in client]
    if everything and not any(isinstance(reply, Record) for reply in everything):
        raise RuntimeError(f"all {len(everything)} requests failed: {everything[0]}")
    return replies


def spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    shares = {"p50": 0.5, "p90": 0.9, "p95": 0.95, "p99": 0.99}
    result = {name: percentile(values, share) for name, share in shares.items()}
    return {"mean": statistics.fmean(values), **result, "max": max(values)}


def time_per_token(record: Record) -> float:
    return (record.last - record.first) / max(1, record.completion_tokens - 1)


def is_within(reply: Record | str, limits: tuple[float, float]) -> bool:
    return (
        isinstance(reply, Record)
        and reply.first - reply.submitted <= limits[0]
        and time_per_token(reply) <= limits[1]
    )


def measure(replies: list[list[Record | str]], skip_first: bool = False) -> dict:
    """Throughput of all requests, and the times of the counted ones.

    With `skip_first`, the first request of every client does not count for the times: it is sent
    into an empty server. A failed request is never within the limits.
    """
    done = [reply for client in replies for reply in client if isinstance(reply, Record)]
    failed = [reply for client in replies for reply in client if isinstance(reply, str)]
    counted = [reply for client in replies for reply in client[1 if skip_first else 0 :]]
    records = [reply for reply in counted if isinstance(reply, Record) and reply.text]
    began, ended = min(item.submitted for item in done), max(item.last for item in done)
    seconds = ended - began
    return {
        "began": began,
        "ended": ended,
        "seconds": seconds,
        "requests": len(done) + len(failed),
        "counted_requests": len(counted),
        "failed_requests": len(failed),
        "first_failures": failed[:3],
        "replies_without_text": sum(not record.text for record in done),
        "requests_per_second": len(done) / seconds,
        "sent_prompt_tokens": sum(record.prompt_tokens for record in done),
        "output_tokens": sum(record.completion_tokens for record in done),
        "output_tokens_per_second": sum(record.completion_tokens for record in done) / seconds,
        "first_token_seconds": spread([record.first - record.submitted for record in records]),
        "seconds_per_token": spread(
            [time_per_token(record) for record in records if record.completion_tokens > 1]
        ),
        "gap_seconds": spread([gap for record in records for gap in record.gaps]),
        "reply_seconds": spread([record.last - record.submitted for record in records]),
        "share_within_limits": {
            name: sum(is_within(reply, limits) for reply in counted) / max(1, len(counted))
            for name, limits in LIMITS.items()
        },
    }


def raw(replies: list[list[Record | str]]) -> list[list[list[float] | str]]:
    """The times and token counts of every request, for anyone who wants to check a number."""

    def row(reply: Record | str) -> list[float] | str:
        if isinstance(reply, str):
            return reply
        times = [round(value, 5) for value in (reply.submitted, reply.first, reply.last)]
        return [*times, reply.prompt_tokens, reply.completion_tokens]

    return [[row(reply) for reply in client] for client in replies]


def read_trace(path: Path, max_prompt: int, max_output: int) -> list[tuple[int, int]]:
    """The prompt and reply lengths of real requests to a chat service (Azure, 2023)."""
    with path.open(encoding="utf-8") as file:
        rows = [
            (int(row["ContextTokens"]), int(row["GeneratedTokens"])) for row in csv.DictReader(file)
        ]
    return [row for row in rows if 16 <= row[0] <= max_prompt and 2 <= row[1] <= max_output]


def arrival_times(rng: random.Random, rate: float, seconds: float) -> list[float]:
    """A Poisson process: independent clients that arrive `rate` times per second on average."""
    times, now = [], rng.expovariate(rate)
    while now < seconds:
        times.append(now)
        now += rng.expovariate(rate)
    return times or [0.0]


@dataclass
class GpuMonitor:
    """Reads the GPU twice per second. Without `nvidia-smi` or a value, the result is None."""

    command: tuple[str, ...] = (
        "nvidia-smi",
        "--query-gpu=power.draw,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
        "--loop-ms=500",
    )
    samples: list[tuple[float, list[float | None]]] = field(default_factory=list)

    def read(self, lines: Iterator[str]) -> None:
        for line in lines:
            values = []
            for text in line.split(","):
                number = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", text)
                values.append(float(number[1]) if number else None)
            if len(values) == 3:
                self.samples.append((time.perf_counter(), values))

    @contextlib.contextmanager
    def running(self) -> Iterator[GpuMonitor]:
        try:
            process = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except OSError:
            yield self
            return
        reader = threading.Thread(target=self.read, args=(process.stdout,), daemon=True)
        reader.start()
        try:
            yield self
        finally:
            process.kill()
            process.wait()
            reader.join(5)

    def between(self, began: float, ended: float) -> dict[str, float | None]:
        rows = [values for moment, values in self.samples if began <= moment <= ended]
        power, memory, busy = (
            [row[column] for row in rows if row[column] is not None] for column in range(3)
        )
        return {
            "watts": statistics.fmean(power) if power else None,
            "gpu_memory_mib": max(memory) if memory else None,
            "gpu_busy_percent": statistics.fmean(busy) if busy else None,
        }
