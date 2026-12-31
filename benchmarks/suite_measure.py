"""What each step of the full benchmark suite measures."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from compare_client import stand_in_server
from compare_engines import (
    Places,
    Running,
    engine_environment,
    server,
    text_maker,
    wait_for_free_gpu,
)
from merging_proxy import merging_proxy
from suite_load import (
    Client,
    GpuMonitor,
    Request,
    arrival_times,
    client_pool,
    measure,
    raw,
    read_trace,
    run_load,
    spread,
)
from suite_plan import Step

VARIANTS = {
    "crowdserve": ("crowdserve", ()),
    "crowdserve-sharing": ("crowdserve", ("--shared-replies",)),
    "crowdserve-no-graphs": ("crowdserve", ("--no-cuda-graphs",)),
    "crowdserve-no-prefix-cache": ("crowdserve", ("--no-prefix-caching",)),
    "crowdserve-reply-cache": ("crowdserve", ("--reply-caching",)),
    "crowdserve-256": ("crowdserve", ("--max-num-seqs", "256")),
    "vllm": ("vllm", ()),
    "vllm-64": ("vllm", ("--max-num-seqs", "64")),
    "sglang": ("sglang", ()),
    "sglang-64": ("sglang", ("--max-running-requests", "64")),
}
CACHE_SIZE = {
    "vllm": re.compile(r"KV cache size: ([\d,]+) tokens"),
    "sglang": re.compile(r"max_total_num_tokens=(\d+)"),
}
BLOCK_TOKENS = 16
QUESTION = "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
SPREAD_SECONDS = 1.0
OWN_LIMITS = (64, 191)
LAST_REPLY_SECONDS = 600


@dataclass(frozen=True)
class Point:
    """`clients` that each send `requests_per_client` requests one after another."""

    clients: int
    requests_per_client: int
    prompt_tokens: int = 512
    shared_tokens: int = 0


@dataclass(frozen=True)
class Crowd:
    """All clients ask one of `questions`. With `own_limits` each has its own reply length."""

    questions: int
    spread_seconds: float = 0.0
    own_limits: bool = False


@dataclass(frozen=True)
class Settings:
    output_tokens: int = 128
    warmup: Point = Point(64, 3)
    load: tuple[Point, ...] = (
        Point(1, 100),
        Point(8, 50),
        Point(32, 20),
        Point(64, 20),
        Point(128, 10),
        Point(256, 8),
        Point(32, 20, prompt_tokens=128),
        Point(32, 10, prompt_tokens=2048),
        Point(32, 20, prompt_tokens=64, shared_tokens=1024),
    )
    switches: tuple[Point, ...] = (
        Point(1, 40),
        Point(32, 20),
        Point(32, 20, prompt_tokens=64, shared_tokens=1024),
    )
    equal_limits: tuple[Point, ...] = (Point(64, 20), Point(256, 8))
    batches: tuple[int, ...] = (1, 8, 32, 64)
    batch_runs: int = 5
    rates: tuple[float, ...] = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)
    rate_seconds: float = 60
    crowd_clients: int = 256
    questions: tuple[int, ...] = (1, 20, 64, 128, 256)
    crowd_warmups: int = 1
    crowd_runs: int = 4
    merging: tuple[Crowd, ...] = (
        Crowd(1),
        Crowd(20),
        Crowd(256),
        Crowd(1, SPREAD_SECONDS),
        Crowd(1, own_limits=True),
        Crowd(20, own_limits=True),
    )
    exam_questions: int = 1319
    exam_tokens: int = 512
    exam_clients: int = 64
    soak_rate: float = 5
    soak_seconds: float = 900
    leaving_share: float = 0.1


QUICK = Settings(
    warmup=Point(4, 1),
    load=(Point(1, 3), Point(64, 2), Point(32, 2, prompt_tokens=64, shared_tokens=1024)),
    switches=(Point(32, 2),),
    equal_limits=(Point(256, 2),),
    batches=(1, 64),
    batch_runs=1,
    rates=(2, 8),
    rate_seconds=8,
    questions=(1, 256),
    crowd_warmups=0,
    crowd_runs=1,
    merging=(Crowd(1), Crowd(20, own_limits=True)),
    exam_questions=64,
    soak_seconds=45,
)


@dataclass
class Context:
    places: Places
    tokenizer: object
    token_range: tuple[int, int]
    settings: Settings
    data: Path
    save: Callable[[dict], None] = lambda result: None
    save_raw: Callable[[object], None] = lambda rows: None
    monitor: GpuMonitor = field(default_factory=GpuMonitor)

    def texts(self, step: Step, what: str) -> tuple[random.Random, Callable]:
        """The same texts for every engine, and other ones for each repeat and workload."""
        rng = random.Random(f"{step.part} {step.repeat} {what}")
        return rng, text_maker(self.tokenizer, rng, self.token_range)


def closed_loop(
    rng: random.Random, new_text: Callable, point: Point, output_tokens: int
) -> list[Client]:
    prefix = (new_text(point.shared_tokens),) if point.shared_tokens else ()
    return [
        Client(
            rng.uniform(0, SPREAD_SECONDS),
            tuple(
                Request(new_text(point.prompt_tokens, *prefix), output_tokens)
                for _ in range(point.requests_per_client)
            ),
        )
        for _ in range(point.clients)
    ]


def fetch_stats(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=30) as response:
        return json.load(response)


def cache_tokens(engine: str, running: Running) -> int | None:
    """How many tokens fit in the KV cache, as the engine itself says."""
    if engine == "crowdserve":
        stats = fetch_stats(running.port)
        kinds = ("free_blocks", "cached_blocks", "active_blocks")
        return sum(stats[kind] for kind in kinds) * BLOCK_TOKENS
    found = CACHE_SIZE[engine].search(running.log.read_text(errors="replace"))
    return int(found[1].replace(",", "")) if found else None


def with_server(context: Context, step: Step, work: Callable) -> dict:
    """Starts the step's server and its clients, and adds what they have in common."""
    engine, flags = VARIANTS[step.name]
    _, new_text = context.texts(step, f"first prompt of {step.name}")
    with (
        client_pool() as pool,
        context.monitor.running(),
        server(engine, context.places, new_text(16), flags=flags) as running,
    ):
        result = {
            "engine": engine,
            "flags": list(flags),
            "start_seconds": running.start_seconds,
            "kv_cache_tokens": cache_tokens(engine, running),
            "points": [],
        }
        work(pool, running, result)
    return result


def run_point(
    context: Context,
    pool: ProcessPoolExecutor,
    running: Running,
    clients: list[Client],
    skip_first: bool,
) -> tuple[dict, list]:
    """Requests may take long after the last client has arrived, but not forever."""
    seconds = max(client.delay for client in clients) + LAST_REPLY_SECONDS
    replies = run_load(pool, running.port, clients, seconds)
    result = measure(replies, skip_first)
    gpu = context.monitor.between(result["began"], result["ended"])
    return result | gpu, replies


def show(step: Step, what: str, result: dict) -> None:
    first, token = result["first_token_seconds"], result["seconds_per_token"]
    times = (
        f"first token p50 {first['p50'] * 1000:.0f} ms, p99 {first['p99'] * 1000:.0f} ms, "
        f"per token p50 {token['p50'] * 1000:.1f} ms, "
        if first and token
        else ""
    )
    print(
        f"{step.id}, {what}: {times}{result['output_tokens_per_second']:,.0f} tokens/s, "
        f"{result['failed_requests']} failed",
        flush=True,
    )


def points(context: Context, step: Step, chosen: tuple[Point, ...]) -> dict:
    """Closed loop: a fixed number of clients, each waiting for its reply (load, switches,
    equal-limits)."""

    def work(pool, running: Running, result: dict) -> None:
        rows = {}
        tokens = context.settings.output_tokens
        rng, new_text = context.texts(step, "warm-up")
        run_load(pool, running.port, closed_loop(rng, new_text, context.settings.warmup, tokens))
        for point in chosen:
            name = (
                f"{point.clients} clients, {point.shared_tokens} shared and "
                f"{point.prompt_tokens} own tokens"
            )
            rng, new_text = context.texts(step, name)
            clients = closed_loop(rng, new_text, point, tokens)
            measured, replies = run_point(context, pool, running, clients, skip_first=True)
            result["points"].append(vars(point) | measured)
            rows[name] = raw(replies)
            show(step, name, measured)
            context.save(result)
        context.save_raw(rows)

    return with_server(context, step, work)


def traffic(context: Context, step: Step) -> dict:
    """Open loop: requests arrive at a given rate, however slow the replies are. Rates above the
    first one at which fewer than half of the requests are within the relaxed limits are left out.
    """
    settings = context.settings
    lengths = read_trace(context.data / "azure-conversations.csv", 3000, 1000)

    def work(pool, running: Running, result: dict) -> None:
        rows = {}
        rng, new_text = context.texts(step, "warm-up")
        warmup = closed_loop(rng, new_text, settings.warmup, settings.output_tokens)
        run_load(pool, running.port, warmup)
        for rate in settings.rates:
            rng, new_text = context.texts(step, f"rate {rate:g}")
            clients = []
            for delay in arrival_times(rng, rate, settings.rate_seconds):
                prompt_tokens, output_tokens = rng.choice(lengths)
                clients.append(Client(delay, (Request(new_text(prompt_tokens), output_tokens),)))
            measured, replies = run_point(context, pool, running, clients, skip_first=False)
            result["points"].append({"rate": rate, "arrival_seconds": settings.rate_seconds})
            result["points"][-1] |= measured
            rows[str(rate)] = raw(replies)
            show(step, f"{rate:g} requests per second", measured)
            context.save(result)
            if measured["share_within_limits"]["relaxed"] < 0.5:
                break
        context.save_raw(rows)

    return with_server(context, step, work)


def crowd(context: Context, step: Step) -> dict:
    """Many clients that ask one of a few questions at the same moment."""
    settings = context.settings

    def run(pool, port: int, questions: int, seconds: float, repeat: int) -> tuple[dict, list]:
        _, new_text = context.texts(step, f"{questions} questions in {seconds:g} s, {repeat}")
        texts = [new_text(512) for _ in range(questions)]
        count = settings.crowd_clients
        clients = [
            Client(seconds * i / count, (Request(texts[i % questions], settings.output_tokens),))
            for i in range(count)
        ]
        replies = run_load(pool, port, clients)
        return measure(replies), raw(replies)

    def work(pool, running: Running, result: dict) -> None:
        rows = {}
        kinds = [(questions, 0.0) for questions in settings.questions] + [(1, SPREAD_SECONDS)]
        with stand_in_server(512) as port:
            result["clients_alone_seconds"] = run(pool, port, 1, 0.0, 0)[0]["seconds"]
        for questions, seconds in kinds:
            repeats = range(settings.crowd_warmups + settings.crowd_runs)
            runs = [run(pool, running.port, questions, seconds, repeat) for repeat in repeats]
            runs = runs[settings.crowd_warmups :]
            point = {"questions": questions, "spread_seconds": seconds}
            result["points"].append(point | {"runs": [measured for measured, _ in runs]})
            rows[f"{questions} in {seconds:g} s"] = [replies for _, replies in runs]
            for measured, _ in runs:
                show(step, f"{questions} questions, {measured['seconds']:.2f} s", measured)
            context.save(result)
        context.save_raw(rows)

    return with_server(context, step, work)


def merging(context: Context, step: Step) -> dict:
    """Shared replies in the engine against a proxy that merges equal requests in front of it.

    Every engine answers the same crowds directly and through the proxy, with new questions each
    time. The proxy adds nothing to an engine that shares replies itself, so it is left out there.
    """
    settings = context.settings
    ways = ("direct",) if step.name == "crowdserve-sharing" else ("direct", "proxy")

    def run(pool, port: int, crowd: Crowd, way: str, repeat: int) -> tuple[dict, list]:
        count, limits = settings.crowd_clients, [settings.output_tokens] * settings.crowd_clients
        if crowd.own_limits:
            rng = random.Random(f"limits {step.repeat} {crowd} {repeat}")
            limits = [rng.randint(*OWN_LIMITS) for _ in range(count)]
        _, new_text = context.texts(step, f"{crowd} {way} {repeat}")
        texts = [new_text(512) for _ in range(crowd.questions)]
        clients = [
            Client(
                crowd.spread_seconds * i / count,
                (Request(texts[i % crowd.questions], limits[i]),),
            )
            for i in range(count)
        ]
        replies = run_load(pool, port, clients)
        return measure(replies), raw(replies)

    def work(pool, running: Running, result: dict) -> None:
        rows = {}
        with stand_in_server(512) as port, merging_proxy(port) as merged:
            for way, port_used in (("direct", port), ("proxy", merged)):
                alone, _ = run(pool, port_used, Crowd(1), way, 0)
                result[f"clients_alone_{way}_seconds"] = alone["seconds"]
        with merging_proxy(running.port) as merged:
            ports = {"direct": running.port, "proxy": merged}
            for crowd in settings.merging:
                runs = {way: [] for way in ways}
                for repeat in range(settings.crowd_warmups + settings.crowd_runs):
                    for way in ways[:: -1 if repeat % 2 else 1]:
                        runs[way].append(run(pool, ports[way], crowd, way, repeat))
                for way, found in runs.items():
                    counted = found[settings.crowd_warmups :]
                    point = vars(crowd) | {"way": way, "runs": [each for each, _ in counted]}
                    result["points"].append(point)
                    rows[f"{crowd} {way}"] = [replies for _, replies in counted]
                    for each, _ in counted:
                        show(step, f"{crowd}, {way}, {each['seconds']:.2f} s", each)
                context.save(result)
        context.save_raw(rows)

    return with_server(context, step, work)


def number_in(text: str) -> float | None:
    """The final answer: the last number in the last box, or without a box the last number."""
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", text)
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxes[-1] if boxes else text)
    return float(numbers[-1].replace(",", "")) if numbers else None


def exam(context: Context) -> tuple[list[str], list[float]]:
    """The grade school math questions of GSM8K as chat prompts, and their answers."""
    lines = (context.data / "gsm8k-test.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines[: context.settings.exam_questions]]
    prompts = [
        context.tokenizer.tokenizer.apply_chat_template(
            [{"role": "user", "content": QUESTION.format(question=item["question"])}],
            add_generation_prompt=True,
            tokenize=False,
        )
        for item in items
    ]
    return prompts, [number_in(item["answer"].split("####")[-1]) for item in items]


def graded(texts: list[str | None], answers: list[float]) -> dict:
    """A failed request (None) is not a wrong answer: the report compares answered questions."""
    return {
        "correct": [
            None if text is None else number_in(text) == answer
            for text, answer in zip(texts, answers, strict=True)
        ],
        "texts": [None if text is None else text.strip() for text in texts],
    }


def quality(context: Context, step: Step) -> dict:
    """The same exam for every engine: does being fast cost correct answers?"""
    settings = context.settings
    prompts, answers = exam(context)
    if step.name == "hugging-face":
        work = {
            "prompts": [context.tokenizer.encode(prompt) for prompt in prompts],
            "output_tokens": settings.exam_tokens,
            "stop_token_ids": sorted(context.tokenizer.stop_token_ids),
            "batch": settings.exam_clients,
        }
        output, start_seconds = hugging_face(context, work)
        texts = [context.tokenizer.decode(token_ids) for token_ids in output["replies"]]
        return {"engine": step.name, "start_seconds": start_seconds} | graded(texts, answers)

    def work(pool, running: Running, result: dict) -> None:
        count = settings.exam_clients
        requests = [Request(prompt, settings.exam_tokens, ignore_eos=False) for prompt in prompts]
        clients = [Client(0.0, tuple(requests[number::count])) for number in range(count)]
        measured, replies = run_point(context, pool, running, clients, skip_first=False)
        texts: list[str | None] = [None] * len(prompts)
        for number, client in enumerate(replies):
            texts[number::count] = [
                None if isinstance(reply, str) else reply.text for reply in client
            ]
        result |= measured | graded(texts, answers)
        show(step, f"{sum(filter(None, result['correct']))} of {len(prompts)} correct", measured)

    return with_server(context, step, work)


def hugging_face(context: Context, work: dict) -> tuple[dict, float]:
    """Runs `suite_worker.py`; gives its result and the seconds from its start to a first token."""
    wait_for_free_gpu()
    places, script = context.places, Path(__file__).with_name("suite_worker.py")
    python = places.python("hugging-face")
    work_file, output_file = places.work / "hf-work.json", places.work / "hf-output.json"
    work_file.write_text(json.dumps({"first_prompt": context.tokenizer.encode("Hello")} | work))
    output_file.unlink(missing_ok=True)
    command = [str(python), str(script), "--model", places.model]
    command += ["--work", str(work_file), "--output", str(output_file)]
    environment = engine_environment(python, places.work / "caches" / "hugging-face")
    began = time.perf_counter()
    subprocess.run(command, check=True, cwd=places.work, env=environment)
    output = json.loads(output_file.read_text())
    return output, output["first_token_at"] - began


def hugging_face_batches(context: Context, step: Step) -> dict:
    settings = context.settings
    _, new_text = context.texts(step, "batches")
    batches = {
        str(size): [
            [context.tokenizer.encode(new_text(512)) for _ in range(size)]
            for _ in range(settings.batch_runs + 1)
        ]
        for size in settings.batches
    }
    with context.monitor.running():
        work = {"batches": batches, "output_tokens": settings.output_tokens}
        output, start_seconds = hugging_face(context, work)
    rows = []
    for size, runs in output["runs"].items():
        for run in runs[1:]:
            seconds, first = run["reply_seconds"], run["first_token_seconds"]
            tokens = int(size) * settings.output_tokens
            rows.append(
                {
                    "clients": int(size),
                    "prompt_tokens": 512,
                    "shared_tokens": 0,
                    "requests": int(size),
                    "failed_requests": 0,
                    "requests_per_second": int(size) / seconds,
                    "output_tokens": tokens,
                    "output_tokens_per_second": tokens / seconds,
                    "seconds": seconds,
                    "first_token_seconds": spread([first] * int(size)),
                    "seconds_per_token": spread(
                        [(seconds - first) / (settings.output_tokens - 1)] * int(size)
                    ),
                    "gap_seconds": None,
                    "reply_seconds": spread([seconds] * int(size)),
                    **context.monitor.between(run["began"], run["ended"]),
                }
            )
            print(f"{step.id}, batch of {size}: {tokens / seconds:,.0f} tokens/s", flush=True)
    return {"engine": "hugging-face", "start_seconds": start_seconds, "points": rows}


def memory_mib(session: int) -> float | None:
    """The memory of all processes of a server, which has its own session."""
    total = 0
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit():
            try:
                if os.getsid(int(folder.name)) == session:
                    text = (folder / "status").read_text()
                    total += int(re.search(r"VmRSS:\s+(\d+)", text)[1])
            except (OSError, TypeError):
                continue
    return total / 1024 or None


def soak(context: Context, step: Step) -> dict:
    """A long run with realistic requests in which some clients leave early."""
    settings = context.settings
    lengths = read_trace(context.data / "azure-conversations.csv", 3000, 1000)

    def work(pool, running: Running, result: dict) -> None:
        rng, new_text = context.texts(step, "requests")
        clients = []
        for delay in arrival_times(rng, settings.soak_rate, settings.soak_seconds):
            prompt_tokens, output_tokens = rng.choice(lengths)
            leaving = rng.random() < settings.leaving_share
            after = rng.randint(1, max(1, output_tokens // 4)) if leaving else None
            request = Request(new_text(prompt_tokens), output_tokens, leave_after=after)
            clients.append(Client(delay, (request,)))
        result["leaving_clients"] = sum(c.requests[0].leave_after is not None for c in clients)
        result["memory_mib_before"] = memory_mib(running.pid)
        measured, replies = run_point(context, pool, running, clients, skip_first=False)
        result |= measured
        stayed = [
            (client.delay, reply)
            for client, reply in zip(clients, replies, strict=True)
            if client.requests[0].leave_after is None
        ]
        third = settings.soak_seconds / 3
        for name, start in (("first_third", 0), ("last_third", 2 * third)):
            chosen = [reply for delay, reply in stayed if start <= delay < start + third]
            result[name] = measure(chosen) if any(chosen) else None
        deadline = time.monotonic() + 60
        while (stats := fetch_stats(running.port))["num_running"] + stats["num_waiting"]:
            if time.monotonic() > deadline:
                break
            time.sleep(0.5)
        result["stats_after"] = stats
        result["memory_mib_after"] = memory_mib(running.pid)
        show(step, "soak", measured)
        context.save_raw(raw(replies))

    return with_server(context, step, work)


def run_step(context: Context, step: Step) -> dict:
    settings = context.settings
    if step.part == "load" and step.name == "hugging-face":
        return hugging_face_batches(context, step)
    chosen = {
        "load": settings.load,
        "switches": settings.switches,
        "equal-limits": settings.equal_limits,
    }
    if step.part in chosen:
        return points(context, step, chosen[step.part])
    parts = {
        "traffic": traffic,
        "crowd": crowd,
        "merging": merging,
        "quality": quality,
        "soak": soak,
    }
    return parts[step.part](context, step)
