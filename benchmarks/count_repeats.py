"""How often do people send a request that somebody has just sent?

Shared replies need equal prompts at nearly the same time. This counts them in WildChat-1M, about a
million conversations with ChatGPT that were published for research
(https://huggingface.co/datasets/allenai/WildChat-1M, license ODC-BY). Only counts are printed and
saved, no text.

A request is one message of a user together with the whole conversation before it, because that is
the prompt an engine sees. The conversations went to several versions of the model, but are counted
as if there was only one. How many requests are in progress at once depends on how busy a service
is, so the main result does not use the time but the order: the share of requests that are equal to
one of the N requests before them.

python benchmarks/count_repeats.py --data <folder with the parquet files>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

COLUMNS = ["timestamp", "hashed_ip", "conversation"]
REQUESTS_BEFORE = (10, 100, 1_000, 10_000, 100_000)
SECONDS_BEFORE = (10, 60, 3_600, 86_400)
WORKERS = 8


class Request(NamedTuple):
    seconds: float
    user: str
    prompt: bytes
    is_first: bool


class Seen(NamedTuple):
    number: int
    seconds: float
    user: str


def requests(conversation: dict) -> Iterator[Request]:
    """The requests of one conversation. Empty messages are left out.

    The time of a message is the one of the reply to it, and otherwise that of the conversation.
    """
    context = hashlib.sha256()
    messages = conversation["conversation"]
    for number, message in enumerate(messages):
        text = message["content"] or ""
        context.update(repr((message["role"], text)).encode())
        if message["role"] != "user" or not text.strip():
            continue
        reply = messages[number + 1] if number + 1 < len(messages) else {}
        moment = reply.get("timestamp") or message.get("timestamp") or conversation["timestamp"]
        user = message.get("hashed_ip") or conversation["hashed_ip"]
        yield Request(moment.timestamp(), user, context.digest(), number == 0)


def shares(gaps: list[float], total: int, limits: Iterable[int]) -> dict[str, float]:
    return {str(limit): sum(gap <= limit for gap in gaps) / total for limit in limits}


def count(found: Iterable[Request]) -> dict:
    """The shares of requests with an equal one shortly before, from anybody and from others."""
    ordered = sorted(found)
    latest: dict[bytes, tuple[Seen, Seen | None]] = {}
    gaps: dict[str, list[tuple[int, float]]] = {"anybody": [], "another user": []}
    for number, request in enumerate(ordered):
        now = Seen(number, request.seconds, request.user)
        last, last_of_other = latest.get(request.prompt, (None, None))
        other = last if last and last.user != request.user else last_of_other
        for name, earlier in (("anybody", last), ("another user", other)):
            if earlier:
                gaps[name].append((number - earlier.number, now.seconds - earlier.seconds))
        latest[request.prompt] = (now, other)
    total = len(ordered)
    return {
        "requests": total,
        "users": len({request.user for request in ordered}),
        "days": (ordered[-1].seconds - ordered[0].seconds) / 86_400,
        "equal_to_one_before": {
            name: {
                "at any time": len(pairs) / total,
                "within_requests": shares([gap for gap, _ in pairs], total, REQUESTS_BEFORE),
                "within_seconds": shares([gap for _, gap in pairs], total, SECONDS_BEFORE),
            }
            for name, pairs in gaps.items()
        },
    }


def read(path: Path) -> list[Request]:
    from pyarrow import parquet

    batches = parquet.ParquetFile(path).iter_batches(batch_size=2_000, columns=COLUMNS)
    return [
        request
        for batch in batches
        for conversation in batch.to_pylist()
        for request in requests(conversation)
    ]


def measure(folder: Path) -> dict:
    paths = sorted(folder.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files in {folder}")
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn")) as pool:
        found = [request for part in pool.map(read, paths) for request in part]
    return {
        "files": len(paths),
        "all messages": count(found),
        "first messages": count(request for request in found if request.is_first),
    }


def report(result: dict) -> str:
    lines = [
        "# How often equal requests occur",
        "",
        (
            "Counted in [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (ODC-BY). "
            "A request is one message together with the whole conversation before it."
        ),
        "",
    ]
    for kind in ("all messages", "first messages"):
        part = result[kind]
        lines += [
            f"## {kind.capitalize()}",
            "",
            (
                f"{part['requests']:,} requests from {part['users']:,} users in "
                f"{part['days']:,.0f} days."
            ),
            "",
            "| Equal to a request | from anybody | from another user |",
            "| --- | ---: | ---: |",
        ]
        found = part["equal_to_one_before"].values()
        names = [(f"among the {n:,} before it", "within_requests", n) for n in REQUESTS_BEFORE]
        names += [(f"in the {n:,} seconds before it", "within_seconds", n) for n in SECONDS_BEFORE]
        for name, key, limit in names:
            cells = " | ".join(f"{each[key][str(limit)]:.3%}" for each in found)
            lines.append(f"| {name} | {cells} |")
        cells = " | ".join(f"{each['at any time']:.3%}" for each in found)
        lines += [f"| at any time before it | {cells} |", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    result = measure(args.data)
    print(report(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
