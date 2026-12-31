"""Multi-turn chat behind the router: routing policies with reply caching off and on (M14, D-047)."""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from benchmark_multi_turn import (
    RESULTS_DIR,
    Options,
    User,
    environment,
    make_workload,
    percentile_90,
)

from crowdserve.config import EngineConfig

POLICIES = ("round-robin", "least-loaded", "prefix-aware")
START_TIMEOUT_SECONDS = 600

Launch = Callable[[str, bool], AbstractContextManager[str]]


@dataclass
class Turn:
    number: int
    text: str
    replica: str
    route: str
    match_share: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    time_to_first_token: float


def run_turn(client: httpx.Client, messages: list[dict], number: int, options: Options):
    body = {
        "messages": messages,
        "max_tokens": options.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    submitted = time.perf_counter()
    first, text, usage, done = None, "", None, False
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        if response.status_code == 400:
            error = json.loads(response.read())["error"]
            if error["code"] == "context_length_exceeded":
                return None
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.read()!r}")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            first = first or time.perf_counter()
            data = line.removeprefix("data: ")
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"]["message"])
            usage = event["usage"] or usage
            for choice in event["choices"]:
                text += choice["delta"].get("content", "")
    if not done:
        raise RuntimeError("The stream ended early")

    matched, length = map(int, response.headers["x-crowdserve-match"].split("/"))
    return Turn(
        number=number,
        text=text,
        replica=response.headers["x-crowdserve-replica"],
        route=response.headers["x-crowdserve-route"],
        match_share=matched / length if length else 0.0,
        prompt_tokens=usage["prompt_tokens"],
        cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
        completion_tokens=usage["completion_tokens"],
        time_to_first_token=first - submitted,
    )


def run_user(url: str, system: str, user: User, options: Options, began: float) -> list[Turn]:
    messages = [{"role": "system", "content": system}]
    turns = []
    with httpx.Client(base_url=url, timeout=None, trust_env=False) as client:
        time.sleep(max(0.0, began + user.start - time.perf_counter()))
        for number in range(options.turns):
            messages.append({"role": "user", "content": user.messages[number]})
            turn = run_turn(client, messages, number + 1, options)
            if turn is None:
                break
            turns.append(turn)
            messages.append({"role": "assistant", "content": turn.text})
            if number + 1 < options.turns:
                time.sleep(user.think_times[number])
    return turns


def is_stale(turn: Turn) -> bool:
    return turn.cached_tokens < 0.5 * turn.match_share * turn.prompt_tokens


def summarize_turns(turns: list[Turn], elapsed: float) -> dict:
    waits = [turn.time_to_first_token for turn in turns]
    by_number: dict[int, list[float]] = {}
    for turn in turns:
        by_number.setdefault(turn.number, []).append(turn.time_to_first_token)
    prefix_routed = [turn for turn in turns if turn.route == "prefix"]
    prompt_tokens = sum(turn.prompt_tokens for turn in turns)
    cached_tokens = sum(turn.cached_tokens for turn in turns)

    return {
        "elapsed_seconds": elapsed,
        "time_to_first_token_p50": statistics.median(waits),
        "time_to_first_token_p90": percentile_90(waits),
        "time_to_first_token_p50_by_turn": {
            str(number): statistics.median(values) for number, values in sorted(by_number.items())
        },
        "output_tokens_per_second": sum(turn.completion_tokens for turn in turns) / elapsed,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cached_share": cached_tokens / prompt_tokens,
        "stale_rate": statistics.mean(map(is_stale, prefix_routed)) if prefix_routed else None,
        "requests_per_replica": dict(sorted(Counter(turn.replica for turn in turns).items())),
        "routes": dict(sorted(Counter(turn.route for turn in turns).items())),
    }


def benchmark(
    launch: Launch, tokenizer, options: Options, token_range: tuple[int, int]
) -> list[dict]:
    cells = []
    for policy in POLICIES:
        for reply_caching in (False, True):
            runs = []
            with launch(policy, reply_caching) as url:
                for number in range(options.warmup_runs + options.runs):
                    workload = make_workload(tokenizer, options, options.seed + number, token_range)
                    began = time.perf_counter()
                    with ThreadPoolExecutor(options.users) as pool:
                        futures = [
                            pool.submit(run_user, url, workload.system, user, options, began)
                            for user in workload.users
                        ]
                        turns = [turn for future in futures for turn in future.result()]
                    result = summarize_turns(turns, time.perf_counter() - began)
                    if number >= options.warmup_runs:
                        runs.append(result)
            print(f"{policy}, reply caching {'on' if reply_caching else 'off'}: done", flush=True)
            cells.append({"policy": policy, "reply_caching": reply_caching, "runs": runs})
    return cells


def report(results: dict) -> str:
    env, options = results["environment"], results["options"]

    def cell_text(values: list[float | None], scale: float, digits: int) -> str:
        known = [value * scale for value in values if value is not None]
        if not known:
            return "n/a"
        return f"{statistics.median(known):.{digits}f} ({percentile_90(known):.{digits}f})"

    def counts(runs: list[dict], key: str) -> str:
        total: Counter = Counter()
        for run in runs:
            total.update(run[key])
        return ", ".join(f"{name}: {count}" for name, count in sorted(total.items()))

    main_rows, turn_rows, route_rows = [], [], []
    numbers = [str(number + 1) for number in range(options["turns"])]
    for cell in results["cells"]:
        runs = cell["runs"]
        name = f"{cell['policy']} | {'on' if cell['reply_caching'] else 'off'}"
        columns = [
            ("time_to_first_token_p50", 1000, 1),
            ("time_to_first_token_p90", 1000, 1),
            ("output_tokens_per_second", 1, 1),
            ("cached_share", 100, 1),
            ("stale_rate", 100, 1),
        ]
        cells = [cell_text([run[key] for run in runs], scale, n) for key, scale, n in columns]
        main_rows.append(f"| {name} | {' | '.join(cells)} |")
        waits = [run["time_to_first_token_p50_by_turn"] for run in runs]
        cells = [cell_text([wait.get(number) for wait in waits], 1000, 1) for number in numbers]
        turn_rows.append(f"| {name} | {' | '.join(cells)} |")
        route_rows.append(
            f"| {name} | {counts(runs, 'requests_per_replica')} | {counts(runs, 'routes')} |"
        )

    lines = [
        "# Routing policies in multi-turn chat",
        "",
        f"- Commit: `{env['commit']}`",
        f"- GPU: {env['gpu']}, driver {env['driver']}, CUDA {env['cuda']} (device `{env['device']}`)",
        f"- PyTorch {env['pytorch']}, Triton {env['triton']}",
        f"- Replicas: {results['replicas']}, all on this machine",
        (
            f"- Workload: {options['users']} users, {options['turns']} turns, "
            f"max_tokens {options['max_tokens']}, seed {options['seed']}"
        ),
        f"- Runs: {options['warmup_runs']} warm-ups, {options['runs']} measured",
        "",
        "Values are the median over runs, with the p90 over runs in brackets.",
        "",
        (
            "| Policy | Reply caching | TTFT p50 (ms) | TTFT p90 (ms) | Output tokens/s "
            "| Prompt tokens cached (%) | Stale routing (%) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|",
        *main_rows,
        "",
        "Time to first token (p50, ms) by turn:",
        "",
        f"| Policy | Reply caching | {' | '.join(numbers)} |",
        f"|---|---|{'---:|' * len(numbers)}",
        *turn_rows,
        "",
        "| Policy | Reply caching | Requests per replica | Routes |",
        "|---|---|---|---|",
        *route_rows,
    ]
    return "\n".join(lines) + "\n"


def free_ports(count: int) -> list[int]:
    probes = [socket.socket() for _ in range(count)]
    try:
        for probe in probes:
            probe.bind(("127.0.0.1", 0))
        return [probe.getsockname()[1] for probe in probes]
    finally:
        for probe in probes:
            probe.close()


def server_command(args: argparse.Namespace, port: int, reply_caching: bool) -> list[str]:
    command = [sys.executable, "-m", "crowdserve.server", "--model", args.model]
    command += ["--port", str(port), "--device", args.device]
    command += ["--gpu-memory-fraction", str(args.gpu_memory_fraction)]
    command += ["--max-num-seqs", str(args.max_num_seqs)]
    command += ["--max-model-len", str(args.max_model_len)]
    if args.num_blocks is not None:
        command += ["--num-blocks", str(args.num_blocks)]
    if reply_caching:
        command.append("--reply-caching")
    return command


def router_command(ports: list[int], port: int, policy: str) -> list[str]:
    urls = ",".join(f"http://127.0.0.1:{port}" for port in ports)
    command = [sys.executable, "-m", "crowdserve.router", "--replicas", urls]
    return [*command, "--port", str(port), "--policy", policy]


def wait_until_healthy(process: subprocess.Popen, port: int, log: Path) -> None:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"A process stopped:\n{log.read_text()[-2000:]}")
        try:
            url = f"http://127.0.0.1:{port}/health"
            if httpx.get(url, timeout=2, trust_env=False).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"A process did not become healthy:\n{log.read_text()[-2000:]}")


@contextmanager
def processes(args: argparse.Namespace, policy: str, reply_caching: bool) -> Iterator[str]:
    *server_ports, router_port = free_ports(args.replicas + 1)
    running: list[subprocess.Popen] = []

    with tempfile.TemporaryDirectory() as directory:

        def start(command: list[str], port: int) -> Path:
            log = Path(directory) / f"{port}.log"
            with log.open("w") as output:
                running.append(subprocess.Popen(command, stdout=output, stderr=output))
            return log

        try:
            for port in server_ports:
                log = start(server_command(args, port, reply_caching), port)
                wait_until_healthy(running[-1], port, log)
            log = start(router_command(server_ports, router_port, policy), router_port)
            wait_until_healthy(running[-1], router_port, log)
            time.sleep(1)
            yield f"http://127.0.0.1:{router_port}"
        finally:
            for process in reversed(running):
                process.terminate()
            for process in running:
                try:
                    process.wait(30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def write_results(results: dict, directory: Path) -> Path:
    env = results["environment"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{env['date']}-{env['commit']}-router-policies.md"
    path.write_text(report(results), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    from crowdserve.tokenizer import Tokenizer

    defaults = Options()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--users", type=int, default=defaults.users)
    parser.add_argument("--turns", type=int, default=defaults.turns)
    parser.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    parser.add_argument("--warmup-runs", type=int, default=defaults.warmup_runs)
    parser.add_argument("--runs", type=int, default=defaults.runs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--num-blocks", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.4)
    args = parser.parse_args(argv)

    config = EngineConfig(
        model_path=args.model,
        device=args.device,
        num_blocks=args.num_blocks,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )
    options = Options(
        users=args.users,
        turns=args.turns,
        max_tokens=args.max_tokens,
        warmup_runs=args.warmup_runs,
        runs=args.runs,
        seed=args.seed,
    )
    tokenizer = Tokenizer(args.model)
    cells = benchmark(
        lambda policy, reply_caching: processes(args, policy, reply_caching),
        tokenizer,
        options,
        (1000, tokenizer.tokenizer.vocab_size),
    )
    results = {
        "environment": environment(config),
        "replicas": args.replicas,
        "options": asdict(options),
        "cells": cells,
    }
    print(report(results))
    print(f"Saved {write_results(results, RESULTS_DIR)}")


if __name__ == "__main__":
    main()
