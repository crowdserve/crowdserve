"""CrowdServe against vLLM, SGLang, nano-vllm and Hugging Face on one GPU (D-053, D-065, D-073)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path

from benchmark_engine import RESULTS_DIR, cell, percentile, percentile_90, summarize, table
from benchmark_multi_turn import command_output, cpu_name
from benchmark_router import free_ports
from compare_client import (
    CLIENT_PROCESSES,
    MODEL_NAME,
    NotReady,
    Record,
    client_processes,
    complete,
    run_clients,
    run_crowd,
    stand_in_server,
)
from compare_worker import MAX_MODEL_LEN, MEMORY_FRACTION

PARTS = ("http", "in-process", "size", "startup-kept", "startup-deleted", "crowd")
SERVERS = ("crowdserve", "vllm", "sglang")
IN_PROCESS = ("crowdserve", "nano-vllm", "hugging-face")
NAMES = {
    "crowdserve": "CrowdServe",
    "vllm": "vLLM",
    "sglang": "SGLang",
    "nano-vllm": "nano-vllm",
    "hugging-face": "Hugging Face `generate()`",
}
FAST_START = {
    "crowdserve": ["--no-cuda-graphs"],
    "vllm": ["--enforce-eager"],
    "sglang": ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"],
}
CROWD = {
    ("crowdserve", "default"): (),
    ("crowdserve", "sharing on"): ("--shared-replies",),
    ("vllm", "default"): (),
    ("sglang", "default"): (),
}
CROWD_ADVANTAGE = 0.10
PACKAGES = {"crowdserve": "crowdserve", "vllm": "vllm", "sglang": "sglang", "nano-vllm": "nanovllm"}
VERSIONS = ("torch", "triton", "transformers")
CUDA_AND_PYTORCH = re.compile(r"(torch|nvidia|cuda|triton)", re.IGNORECASE)
TEST_PROMPT = "The capital of France is Paris. The capital of Germany is"
TEST_OUTPUT_TOKENS = 32
START_TIMEOUT_SECONDS = 900
FIRST_REPLY_TOKENS = 8
REPO = Path(__file__).resolve().parents[1]


@dataclass
class Options:
    warmup_runs: int = 3
    runs: int = 5
    starts: int = 5
    seed: int = 0
    concurrency: tuple[int, ...] = (1, 8, 32, 64)
    requests_per_client: int = 4
    prompt_tokens: int = 512
    output_tokens: int = 128
    shared_concurrency: int = 32
    prefix_tokens: int = 1024
    own_tokens: int = 64
    startup_prompt_tokens: int = 16
    crowd_clients: int = 256
    crowd_questions: tuple[int, ...] = (1, 20, 256)
    crowd_spread_seconds: float = 1.0
    crowd_warmup_runs: int = 1


@dataclass
class Places:
    engines: Path
    model: str
    work: Path

    def python(self, engine: str) -> Path:
        environment = "crowdserve" if engine == "hugging-face" else engine
        return self.engines / environment / "bin" / "python"


@dataclass
class Running:
    """A server that has sent its first token, `start_seconds` after its start."""

    port: int
    start_seconds: float
    pid: int
    log: Path


def text_maker(tokenizer, rng: random.Random, token_range: tuple[int, int]) -> Callable:
    """Random texts that encode to exactly `count` tokens after the shared start `prefix`.

    They contain no broken characters. A model likes to repeat those, and a reply of only broken
    characters is sent at the very end by CrowdServe and SGLang, and never by vLLM.
    """

    def decode(token_ids: list[int]) -> str:
        return tokenizer.decode(token_ids).replace("\ufffd", "")

    def new_text(count: int, prefix: str = "") -> str:
        prefix_ids = tokenizer.encode(prefix) if prefix else []
        for _ in range(1000):
            random_ids = [rng.randrange(*token_range) for _ in range(count)]
            own = decode(random_ids)
            for _ in range(5):
                own_ids = tokenizer.encode(prefix + own)[len(prefix_ids) :]
                if len(own_ids) == count:
                    break
                own_ids += [rng.randrange(*token_range) for _ in range(count)]
                own = decode(own_ids[:count])
            token_ids = tokenizer.encode(prefix + own)
            if len(token_ids) == len(prefix_ids) + count and (
                token_ids[: len(prefix_ids)] == prefix_ids
            ):
                return prefix + own
        raise RuntimeError(f"found no text with exactly {count} tokens")

    return new_text


def check(records: list[Record], prompt_tokens: int, output_tokens: int) -> None:
    for record in records:
        counts = record.prompt_tokens, record.completion_tokens
        if counts != (prompt_tokens, output_tokens):
            raise RuntimeError(
                f"expected {prompt_tokens} prompt and {output_tokens} output tokens, got {counts}"
            )


def measure(records: list[Record]) -> dict[str, float]:
    """A reply without visible text has no first token to time, but its tokens count."""
    visible = [record for record in records if record.text]
    first = [record.first - record.submitted for record in visible]
    per_token = [
        (record.last - record.first) / (record.completion_tokens - 1) for record in visible
    ]
    elapsed = max(record.last for record in records) - min(record.submitted for record in records)
    return {
        "ttft_p50_seconds": statistics.median(first),
        "ttft_p90_seconds": percentile_90(first),
        "tpot_p50_seconds": statistics.median(per_token),
        "tpot_p90_seconds": percentile_90(per_token),
        "output_tokens_per_second": sum(record.completion_tokens for record in records) / elapsed,
        "replies_without_text": len(records) - len(visible),
    }


def server_command(engine: str, python: Path, model: str, port: int, fast: bool) -> list[str]:
    length, memory = str(MAX_MODEL_LEN), str(MEMORY_FRACTION)
    if engine == "crowdserve":
        command = [str(python), "-m", "crowdserve.server", "--model", model]
        command += ["--max-model-len", length, "--gpu-memory-fraction", memory]
    elif engine == "vllm":
        command = [str(python.with_name("vllm")), "serve", model]
        command += ["--served-model-name", MODEL_NAME, "--dtype", "bfloat16"]
        command += ["--max-model-len", length, "--gpu-memory-utilization", memory]
    else:
        command = [str(python), "-m", "sglang.launch_server", "--model-path", model]
        command += ["--served-model-name", MODEL_NAME, "--dtype", "bfloat16"]
        command += ["--context-length", length, "--mem-fraction-static", memory]
    return [*command, "--port", str(port), *(FAST_START[engine] if fast else [])]


def engine_environment(python: Path, caches: Path) -> dict[str, str]:
    """Every compile cache of an engine ends up in `caches`, whatever the engine calls it."""
    temporary = caches / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    hidden = ("PYTHONPATH", "XDG_CACHE_HOME", "VIRTUAL_ENV")
    environment = {key: value for key, value in os.environ.items() if key not in hidden}
    return environment | {
        "HOME": str(caches),
        "TMPDIR": str(temporary),
        "PATH": f"{python.parent}:{environment['PATH']}",
        "HF_HUB_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    }


def gpu_memory_used() -> int:
    used = command_output("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
    return int(used.split()[0]) if used else 0


def wait_for_free_gpu(limit_mib: int = 500, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while (used := gpu_memory_used()) > limit_mib:
        if time.monotonic() > deadline:
            raise RuntimeError(f"another process still uses {used} MiB of GPU memory")
        time.sleep(0.5)


def stop(process: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(30)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


@contextlib.contextmanager
def server(
    engine: str, places: Places, prompt: str, fast: bool = False, flags: tuple[str, ...] = ()
) -> Iterator[Running]:
    wait_for_free_gpu()
    (port,) = free_ports(1)
    python = places.python(engine)
    command = [*server_command(engine, python, places.model, port, fast), *flags]
    log = places.work / f"{engine}.log"
    environment = engine_environment(python, places.work / "caches" / engine)
    with log.open("w") as output:
        began = time.perf_counter()
        process = subprocess.Popen(
            command,
            cwd=places.work,
            env=environment,
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
    try:
        record = asyncio.run(first_reply(process, port, prompt))
        yield Running(port, record.first - began, process.pid, log)
    except Exception as error:
        tail = log.read_text(errors="replace")[-3000:]
        raise RuntimeError(f"{error!r}\nEnd of the server's log:\n{tail}") from error
    finally:
        stop(process)


async def first_reply(process: subprocess.Popen, port: int, prompt: str) -> Record:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"the server stopped with exit code {process.returncode}")
        try:
            async with asyncio.timeout(max(1, deadline - time.monotonic())):
                record = await complete(port, prompt, FIRST_REPLY_TOKENS)
                if record.completion_tokens != FIRST_REPLY_TOKENS:
                    raise RuntimeError(f"the first reply has {record.completion_tokens} tokens")
                return record
        except NotReady as reason:
            if time.monotonic() > deadline:
                raise RuntimeError(f"not ready after {START_TIMEOUT_SECONDS} s") from reason
            await asyncio.sleep(0.05)


def shuffled(items: tuple, seed: int, part: str) -> list:
    return random.Random(f"{seed} {part}").sample(items, len(items))


def attempt(errors: list[dict], part: str, engine: str, work: Callable[[], dict]) -> list[dict]:
    try:
        return [work()]
    except Exception as error:  # noqa: BLE001
        print(f"{part}, {engine}: FAILED\n{error}", flush=True)
        errors.append({"part": part, "engine": engine, "error": str(error)})
        return []


def http_workloads(new_text: Callable, options: Options) -> list[dict]:
    """All prompts are made before the first server starts, and every server gets the same."""
    workloads = []
    for clients in options.concurrency:
        workloads.append({"name": "sweep", "clients": clients, "tokens": options.prompt_tokens})
    shared_tokens = options.prefix_tokens + options.own_tokens
    workloads.append(
        {"name": "shared", "clients": options.shared_concurrency, "tokens": shared_tokens}
    )
    for workload in workloads:
        workload["runs"] = []
        for _ in range(options.warmup_runs + options.runs):
            shared = workload["name"] == "shared"
            start = (new_text(options.prefix_tokens),) if shared else ()
            count = options.own_tokens if shared else options.prompt_tokens
            workload["runs"].append(
                [
                    [new_text(count, *start) for _ in range(options.requests_per_client)]
                    for _ in range(workload["clients"])
                ]
            )
    return workloads


def http(places: Places, new_text: Callable, options: Options, errors: list[dict]) -> dict:
    workloads = http_workloads(new_text, options)
    first_prompt = new_text(options.startup_prompt_tokens)

    def run(engine: str) -> dict:
        points = []
        with server(engine, places, first_prompt) as running:
            port = running.port
            test = asyncio.run(complete(port, TEST_PROMPT, TEST_OUTPUT_TOKENS))
            for workload in workloads:
                runs = []
                for clients in workload["runs"]:
                    records = asyncio.run(run_clients(port, clients, options.output_tokens))
                    check(records, workload["tokens"], options.output_tokens)
                    runs.append(measure(records))
                runs = runs[options.warmup_runs :]
                point = {key: workload[key] for key in ("name", "clients")}
                points.append(point | {"summary": summarize(runs), "runs": runs})
                speed = cell(points[-1]["summary"], "output_tokens_per_second")
                print(
                    f"http, {engine}, {point['name']}, {point['clients']} clients: "
                    f"{speed} tokens/s",
                    flush=True,
                )
        return {"engine": engine, "test_text": test.text, "points": points}

    results = []
    for engine in shuffled(SERVERS, options.seed, "http"):
        results += attempt(errors, "http", engine, lambda engine=engine: run(engine))
    return {"http": results}


def measure_crowd(records: list[Record]) -> dict[str, float]:
    first = [record.first - record.submitted for record in records if record.text]
    began = min(record.submitted for record in records)
    return {
        "all_complete_seconds": max(record.last for record in records) - began,
        "ttft_p50_seconds": statistics.median(first),
        "ttft_p99_seconds": percentile(first, 0.99),
        "reply_p50_seconds": statistics.median(
            record.last - record.submitted for record in records
        ),
        "replies_without_text": len(records) - len(first),
    }


def crowd_workloads(new_text: Callable, options: Options) -> list[dict]:
    """Every run has its own questions, and every server gets the same ones."""
    count = options.crowd_clients
    kinds = [(questions, 0.0) for questions in options.crowd_questions]
    workloads = []
    for questions, spread in [*kinds, (1, options.crowd_spread_seconds)]:
        runs = []
        for _ in range(crowd_warmups(options) + options.runs):
            texts = [new_text(options.prompt_tokens) for _ in range(questions)]
            runs.append([(spread * i / count, texts[i % questions]) for i in range(count)])
        workloads.append({"questions": questions, "spread_seconds": spread, "runs": runs})
    return workloads


def crowd_warmups(options: Options) -> int:
    return min(options.crowd_warmup_runs, options.warmup_runs)


def crowd(places: Places, new_text: Callable, options: Options, errors: list[dict]) -> dict:
    workloads = crowd_workloads(new_text, options)
    first_prompt = new_text(options.startup_prompt_tokens)

    def crowd_runs(pool, port: int, arrivals: list[list]) -> list[dict[str, float]]:
        runs = []
        for run in arrivals:
            records = run_crowd(pool, port, run, options.output_tokens)
            check(records, options.prompt_tokens, options.output_tokens)
            runs.append(measure_crowd(records))
        return runs[crowd_warmups(options) :]

    def run(pool, engine: str, settings: str) -> dict:
        points = []
        flags = CROWD[engine, settings]
        with server(engine, places, first_prompt, flags=flags) as running:
            for workload in workloads:
                runs = crowd_runs(pool, running.port, workload["runs"])
                point = {key: workload[key] for key in ("questions", "spread_seconds")}
                points.append(point | {"summary": summarize(runs), "runs": runs})
                print(
                    f"crowd, {engine}, {settings}, different questions {point['questions']}, "
                    f"arriving within {point['spread_seconds']:g} s: "
                    f"{cell(points[-1]['summary'], 'all_complete_seconds', 1, 2)} s",
                    flush=True,
                )
        return {"engine": engine, "settings": settings, "points": points}

    results = []
    with client_processes() as pool:
        with stand_in_server(options.prompt_tokens) as port:
            alone = summarize(crowd_runs(pool, port, workloads[0]["runs"]))
        print(f"crowd, clients alone: {cell(alone, 'all_complete_seconds', 1, 2)} s", flush=True)
        for engine, settings in shuffled(tuple(CROWD), options.seed, "crowd"):
            results += attempt(
                errors,
                "crowd",
                engine,
                lambda engine=engine, settings=settings: run(pool, engine, settings),
            )
    return {"crowd": results, "crowd_clients_alone": alone}


def crowd_changes(entries: list[dict], engine: str) -> list[float] | None:
    """CrowdServe's time with sharing on against another engine's (D-066, D-076)."""

    def seconds(name: str, settings: str) -> list[float]:
        return [
            point["summary"]["all_complete_seconds"]["median"]
            for entry in entries
            if (entry["engine"], entry["settings"]) == (name, settings)
            for point in entry["points"][:2]
        ]

    pairs = list(zip(seconds("crowdserve", "sharing on"), seconds(engine, "default"), strict=False))
    return [ours / other - 1 for ours, other in pairs] or None


def run_worker(engine: str, places: Places, work: dict) -> dict:
    wait_for_free_gpu()
    python = places.python(engine)
    work_file, output_file = places.work / "work.json", places.work / "output.json"
    work_file.write_text(json.dumps(work))
    output_file.unlink(missing_ok=True)
    command = [str(python), str(Path(__file__).with_name("compare_worker.py"))]
    command += ["--engine", engine, "--model", places.model]
    command += ["--work", str(work_file), "--output", str(output_file)]
    environment = engine_environment(python, places.work / "caches" / engine)
    done = subprocess.run(
        command,
        check=False,
        cwd=places.work,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if not output_file.exists():
        raise RuntimeError(f"exit code {done.returncode}\n{done.stdout[-3000:]}")
    return json.loads(output_file.read_text())


def equal_start(tokens: list[int], others: list[int]) -> int:
    pairs = zip(tokens, others, strict=True)
    return next((i for i, (one, other) in enumerate(pairs) if one != other), len(tokens))


def in_process(
    places: Places, tokenizer, new_text: Callable, options: Options, errors: list[dict]
) -> dict:
    work = {
        "output_tokens": options.output_tokens,
        "test_prompt": tokenizer.encode(TEST_PROMPT),
        "test_output_tokens": TEST_OUTPUT_TOKENS,
        "greedy": None,
        "batches": {},
    }
    work["greedy"] = run_worker("hugging-face", places, work)["test_output"]
    work["batches"] = {
        str(count): [
            [tokenizer.encode(new_text(options.prompt_tokens)) for _ in range(count)]
            for _ in range(options.warmup_runs + options.runs)
        ]
        for count in options.concurrency
    }

    def run(engine: str) -> dict:
        output = run_worker(engine, places, work)
        points = []
        for count, seconds in output["seconds"].items():
            tokens = int(count) * options.output_tokens
            runs = [
                {"output_tokens_per_second": tokens / value}
                for value in seconds[options.warmup_runs :]
            ]
            points.append({"prompts": int(count), "summary": summarize(runs), "runs": runs})
        print(f"in process, {engine}: done", flush=True)
        return {
            "engine": engine,
            "temperature": output["temperature"],
            "same_as_greedy": equal_start(output["test_output"], work["greedy"]),
            "test_text": tokenizer.decode(output["test_output"]),
            "points": points,
        }

    results = []
    for engine in shuffled(IN_PROCESS, options.seed, "in-process"):
        results += attempt(errors, "in-process", engine, lambda engine=engine: run(engine))
    return {"in_process": results}


def startup(
    places: Places, new_text: Callable, options: Options, errors: list[dict], keep: bool
) -> dict:
    part = "startup-kept" if keep else "startup-deleted"
    for file in Path(places.model).glob("*"):
        if file.is_file():
            file.read_bytes()

    def run(engine: str, fast: bool) -> dict:
        caches = places.work / "caches" / engine
        seconds = []
        for number in range(options.starts + 1):
            if number == 0 or not keep:
                shutil.rmtree(caches, ignore_errors=True)
            prompt = new_text(options.startup_prompt_tokens)
            with server(engine, places, prompt, fast) as running:
                seconds.append(running.start_seconds)
        runs = [{"seconds": value} for value in seconds[1:]]
        settings = "fast start" if fast else "default"
        print(f"{part}, {engine}, {settings}: {cell(summarize(runs), 'seconds')} s", flush=True)
        return {
            "engine": engine,
            "settings": settings,
            "unmeasured_first_start_seconds": seconds[0],
            "summary": summarize(runs),
            "runs": runs,
        }

    results = []
    choices = tuple((engine, fast) for engine in SERVERS for fast in (False, True))
    for engine, fast in shuffled(choices, options.seed, part):
        results += attempt(errors, part, engine, lambda engine=engine, fast=fast: run(engine, fast))
    return {part.replace("-", "_"): results}


def site_packages(places: Places, engine: str) -> Path:
    (path,) = places.python(engine).parents[1].glob("lib/python*/site-packages")
    return path


def folder_size(path: Path) -> int:
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(folder_size(child) for child in path.iterdir())


def source_lines(folder: Path, suffixes: tuple[str, ...]) -> int:
    return sum(
        sum(1 for line in file.read_text(errors="replace").splitlines() if line.strip())
        for file in folder.rglob("*")
        if file.suffix in suffixes
        and file.is_file()
        and not {"test", "tests", "third_party"} & set(file.relative_to(folder).parts)
    )


def size(places: Places, errors: list[dict]) -> dict:
    def run(engine: str) -> dict:
        site = site_packages(places, engine)
        installed = {
            item.metadata["Name"].lower(): item for item in distributions(path=[str(site)])
        }
        big = {
            file.parts[0]
            for name, item in installed.items()
            if CUDA_AND_PYTORCH.match(name)
            for file in item.files or []
            if file.parts[0] not in ("..", "__pycache__")
        }
        lines = source_lines(site / PACKAGES[engine], (".py",))
        if engine == "crowdserve":
            lines += source_lines(REPO / "csrc", (".cpp", ".h", ".hpp"))
        total = folder_size(site.parents[2])
        return {
            "engine": engine,
            "bytes": total,
            "bytes_without_cuda_and_pytorch": total
            - sum(folder_size(site / name) for name in big if (site / name).exists()),
            "packages": len(installed),
            "source_lines": lines,
        }

    results = []
    for engine in PACKAGES:
        results += attempt(errors, "size", engine, lambda engine=engine: run(engine))
    return {"size": results}


def versions(places: Places) -> dict[str, dict[str, str]]:
    result = {}
    for engine, package in PACKAGES.items():
        with contextlib.suppress(ValueError):
            site = site_packages(places, engine)
            found = {
                item.metadata["Name"].lower(): item.version
                for item in distributions(path=[str(site)])
            }
            wanted = ({"nanovllm": "nano-vllm"}.get(package, package), *VERSIONS)
            result[engine] = {name: found[name] for name in wanted if name in found}
    return result


def environment(places: Places) -> dict:
    def gpu(field: str) -> str | None:
        return command_output("nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader")

    return {
        "commit": os.environ.get("CROWDSERVE_COMMIT")
        or command_output("git", "rev-parse", "--short", "HEAD")
        or "unknown",
        "date": str(datetime.now(UTC).date()),
        "gpu": gpu("name"),
        "driver": gpu("driver_version"),
        "cpu": cpu_name(),
        "cpu_count": len(os.sched_getaffinity(0)),
        "versions": versions(places),
        "nano_vllm_commit": os.environ.get("NANO_VLLM_COMMIT"),
    }


def in_order(entries: list[dict]) -> list[dict]:
    return sorted(entries, key=lambda entry: list(NAMES).index(entry["engine"]))


def http_section(entries: list[dict], options: dict) -> list[str]:
    lines = [
        "## Over HTTP",
        "",
        (
            f"*sweep*: {options['prompt_tokens']} prompt tokens. *shared*: prompts share their "
            f"first {options['prefix_tokens']} tokens and have {options['own_tokens']} of their "
            f"own; the shared part is new in every run. {options['output_tokens']} output tokens, "
            f"{options['requests_per_client']} requests per client, one after another."
        ),
        "",
    ]
    columns = ["Engine", "Workload", "Clients", "TTFT p50 (ms)", "TTFT p90 (ms)"]
    columns += ["TPOT p50 (ms)", "TPOT p90 (ms)", "Output tokens/s"]
    rows = []
    for number in range(max((len(entry["points"]) for entry in entries), default=0)):
        for entry in in_order(entries):
            point = entry["points"][number]
            row = [NAMES[entry["engine"]], point["name"], point["clients"]]
            for key in ("ttft_p50", "ttft_p90", "tpot_p50", "tpot_p90"):
                row.append(cell(point["summary"], f"{key}_seconds", 1000, 2))
            rows.append([*row, cell(point["summary"], "output_tokens_per_second")])
    lines += table(columns, rows, 2)
    silent = ", ".join(
        f"{NAMES[entry['engine']]} "
        f"{sum(run['replies_without_text'] for point in entry['points'] for run in point['runs'])}"
        for entry in in_order(entries)
    )
    lines += [
        f"Replies without visible text count for tokens per second, not for TTFT and TPOT: {silent}.",
        "",
    ]
    lines += [f'Reply to "{TEST_PROMPT}", {TEST_OUTPUT_TOKENS} tokens:', ""]
    lines += [f"- {NAMES[e['engine']]}: `{e['test_text']!r}`" for e in in_order(entries)]
    return [*lines, ""]


def crowd_section(entries: list[dict], alone: dict, options: dict) -> list[str]:
    tokens = options["crowd_clients"] * options["output_tokens"]
    lines = [
        "## A crowd asks at the same time",
        "",
        (
            f"{options['crowd_clients']} clients send one request each, over HTTP: "
            f"{options['prompt_tokens']} prompt tokens, {options['output_tokens']} output tokens, "
            f"new questions in every run, {options['runs']} runs after "
            f"{crowd_warmups(Options(**options))} that is not counted. In the last workload the "
            "requests arrive evenly spread over the time given."
        ),
        "",
    ]
    columns = ["Engine", "Settings", "Different questions", "Arrive within (s)"]
    columns += ["All replies complete (s)", "TTFT p50 (ms)", "TTFT p99 (ms)"]
    columns += ["Reply complete p50 (s)"]
    ordered = sorted(entries, key=lambda e: list(CROWD).index((e["engine"], e["settings"])))
    rows = []
    for number in range(max((len(entry["points"]) for entry in ordered), default=0)):
        for entry in ordered:
            point = entry["points"][number]
            summary = point["summary"]
            row = [NAMES[entry["engine"]], entry["settings"], point["questions"]]
            row += [f"{point['spread_seconds']:g}", cell(summary, "all_complete_seconds", 1, 2)]
            row += [cell(summary, f"ttft_{key}_seconds", 1000, 0) for key in ("p50", "p99")]
            rows.append([*row, cell(summary, "reply_p50_seconds", 1, 2)])
    lines += table(columns, rows, 2)
    seconds = alone["all_complete_seconds"]["median"]
    lines += [
        (
            f"The clients run in {CLIENT_PROCESSES} processes. With a stand-in server that sends "
            f"every token as its own event, as fast as it can, all replies are complete after "
            f"{seconds:.2f} s, or {tokens / seconds:,.0f} tokens per second."
        ),
        "",
    ]
    asked = " and ".join(str(count) for count in options["crowd_questions"][:2])
    for engine in ("vllm", "sglang"):
        found = crowd_changes(entries, engine)
        if found:
            changes = " and ".join(f"{change:+.0%}" for change in found)
            verdict = "yes" if max(found) <= -CROWD_ADVANTAGE else "no"
            lines.append(
                f"- CrowdServe against {NAMES[engine]}, time until all replies are complete, with "
                f"{asked} different questions: {changes}. At least {CROWD_ADVANTAGE:.0%} less in "
                f"both cases (D-066): {verdict}."
            )
    silent = sum(
        run["replies_without_text"]
        for entry in entries
        for point in entry["points"]
        for run in point["runs"]
    )
    return [*lines, f"- Replies without visible text, which have no TTFT: {silent}.", ""]


def in_process_section(entries: list[dict], options: dict) -> list[str]:
    lines = [
        "## In process",
        "",
        (
            f"All prompts are submitted together, {options['prompt_tokens']} prompt tokens and "
            f"{options['output_tokens']} output tokens each. CrowdServe turns every token into text "
            "as it arrives; the other two return tokens, or text once at the end."
        ),
        "",
    ]
    counts = options["concurrency"]
    columns = ["Output tokens/s, by number of prompts", *(str(count) for count in counts)]
    rows = [
        [NAMES[entry["engine"]]]
        + [cell(point["summary"], "output_tokens_per_second") for point in entry["points"]]
        for entry in in_order(entries)
    ]
    lines += table(columns, rows)
    lines += [f'Reply to "{TEST_PROMPT}", {TEST_OUTPUT_TOKENS} tokens:', ""]
    for entry in in_order(entries):
        lines.append(
            f"- {NAMES[entry['engine']]}, temperature {entry['temperature']:g}, first "
            f"{entry['same_as_greedy']} tokens as greedy Hugging Face: `{entry['test_text']!r}`"
        )
    return [*lines, ""]


def startup_section(entries: list[dict], options: dict, kept: bool) -> list[str]:
    title = "kept from an earlier start" if kept else "deleted before every start"
    rows = [
        [
            NAMES[entry["engine"]],
            f"`{' '.join(FAST_START[entry['engine']])}`"
            if entry["settings"] == "fast start"
            else "default",
            cell(entry["summary"], "seconds"),
        ]
        for entry in sorted(in_order(entries), key=lambda entry: entry["settings"] != "default")
    ]
    return [
        f"## Startup, compile caches {title}",
        "",
        (
            f"Seconds from starting the server to the first token of a "
            f"{options['startup_prompt_tokens']}-token prompt, {options['starts']} starts after "
            "one that is not counted."
        ),
        "",
        *table(["Engine", "Settings", "Seconds"], rows, 2),
    ]


def size_section(entries: list[dict]) -> list[str]:
    rows = [
        [
            NAMES[entry["engine"]],
            f"{entry['bytes'] / 1e9:.2f}",
            f"{entry['bytes_without_cuda_and_pytorch'] / 1e9:.2f}",
            entry["packages"],
            f"{entry['source_lines']:,}",
        ]
        for entry in in_order(entries)
    ]
    columns = ["Engine", "Installed (GB)", "Without CUDA and PyTorch packages (GB)"]
    columns += ["Python packages", "Lines of its own code"]
    return [
        "## Size",
        "",
        (
            "Lines are non-blank lines of the Python files in the installed package, without tests "
            "and third-party code; for CrowdServe also its C++ files. vLLM and SGLang have more code that is only "
            "installed in compiled form and is not counted."
        ),
        "",
        *table(columns, rows),
    ]


def report(results: dict) -> str:
    env, options = results["environment"], results["options"]
    lines = [
        "# Comparison with other engines",
        "",
        f"- Commit: `{env['commit']}`",
        f"- GPU: {env['gpu']}, driver {env['driver']}",
        f"- CPU: {env['cpu']}, {env['cpu_count']} cores",
        (
            f"- Same for all: Qwen2.5-0.5B-Instruct, `bfloat16`, at most {MAX_MODEL_LEN} tokens "
            f"per request, {MEMORY_FRACTION:.0%} of the GPU memory, greedy, `ignore_eos`"
        ),
        (
            f"- Runs: {options['warmup_runs']} warm-ups, {options['runs']} measured, "
            f"seed {options['seed']}"
        ),
    ]
    for engine, found in env["versions"].items():
        text = ", ".join(f"{name} {version}" for name, version in found.items())
        commit = f" (commit `{env['nano_vllm_commit']}`)" if engine == "nano-vllm" else ""
        lines.append(f"- {NAMES[engine]} environment: {text}{commit}")
    lines += [
        "",
        "Values are the median over runs, with the p90 over runs in brackets.",
        "",
    ]
    if "http" in results:
        lines += http_section(results["http"], options)
    if "in_process" in results:
        lines += in_process_section(results["in_process"], options)
    for key, kept in (("startup_deleted", False), ("startup_kept", True)):
        if key in results:
            lines += startup_section(results[key], options, kept)
    if "size" in results:
        lines += size_section(results["size"])
    if "crowd" in results:
        lines += crowd_section(results["crowd"], results["crowd_clients_alone"], options)
    if results["errors"]:
        lines += ["## Errors", ""]
        for error in results["errors"]:
            lines += [f"{error['part']}, {NAMES[error['engine']]}:", ""]
            lines += ["```", error["error"], "```", ""]
    return "\n".join(lines)


def write_results(results: dict, parts: list[str], directory: Path) -> Path:
    env = results["environment"]
    directory.mkdir(parents=True, exist_ok=True)
    name = "-".join(["comparison", *parts])
    path = directory / f"{env['date']}-{env['commit']}-{name}.md"
    path.write_text(report(results), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return path


def compare(
    places: Places, tokenizer, token_range: tuple[int, int], options: Options, parts: list[str]
) -> dict:
    errors: list[dict] = []
    results: dict = {}

    def texts(part: str) -> Callable:
        return text_maker(tokenizer, random.Random(f"{options.seed} {part} text"), token_range)

    if "http" in parts:
        results |= http(places, texts("http"), options, errors)
    if "in-process" in parts:
        results |= in_process(places, tokenizer, texts("in-process"), options, errors)
    for part in ("startup-kept", "startup-deleted"):
        if part in parts:
            keep = part == "startup-kept"
            results |= startup(places, texts(part), options, errors, keep)
    if "size" in parts:
        results |= size(places, errors)
    if "crowd" in parts:
        results |= crowd(places, texts("crowd"), options, errors)
    return results | {"errors": errors}


def main(argv: list[str] | None = None) -> None:
    from crowdserve.tokenizer import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--engines", type=Path, required=True, help="one environment per engine")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--warmup-runs", type=int, default=Options.warmup_runs)
    parser.add_argument("--runs", type=int, default=Options.runs)
    parser.add_argument("--starts", type=int, default=Options.starts)
    parser.add_argument("--seed", type=int, default=Options.seed)
    args = parser.parse_args(argv)

    options = replace(
        Options(),
        warmup_runs=args.warmup_runs,
        runs=args.runs,
        starts=args.starts,
        seed=args.seed,
    )
    tokenizer = Tokenizer(args.model)
    token_range = (1000, tokenizer.tokenizer.vocab_size)
    with tempfile.TemporaryDirectory(prefix="compare-") as work:
        places = Places(args.engines.resolve(), str(Path(args.model).resolve()), Path(work))
        results = {"environment": environment(places), "options": asdict(options)}
        results |= compare(places, tokenizer, token_range, options, args.parts)

    path = write_results(results, args.parts, RESULTS_DIR)
    print(path.read_text(encoding="utf-8"))
    print(f"Saved {path}")
    if results["errors"]:
        sys.exit(f"{len(results['errors'])} part(s) failed, see above")


if __name__ == "__main__":
    main()
