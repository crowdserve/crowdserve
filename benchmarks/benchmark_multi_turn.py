"""Multi-turn chat on one replica, reply caching off and on (M13, D-045)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import queue
import random
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import torch

from crowdserve.config import EngineConfig
from crowdserve.engine import LLMEngine
from crowdserve.engine_thread import EngineThread
from crowdserve.kernels.paged_attention import triton, triton_available
from crowdserve.model.loader import load_model
from crowdserve.sampling import SamplingParams

RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class Options:
    users: int = 32
    turns: int = 5
    max_tokens: int = 128
    warmup_runs: int = 3
    runs: int = 5
    seed: int = 0
    system_tokens: int = 256
    user_tokens: int = 64
    mean_start_gap: float = 0.5
    mean_think_time: float = 2.0


@dataclass
class User:
    start: float
    messages: list[str]
    think_times: list[float]


@dataclass
class Workload:
    system: str
    users: list[User]


@dataclass
class Turn:
    number: int
    text: str
    prompt_tokens: int
    completion_tokens: int
    time_to_first_token: float
    decode_time: float
    matching_tokens: int


class CountingRuntime:
    def __init__(self, runtime) -> None:
        self._runtime = runtime
        self.prefill_tokens = 0

    def schedule(self):
        output = self._runtime.schedule()
        decodes = len(output.is_prefill) - int(output.is_prefill.sum())
        self.prefill_tokens += len(output.input_token_ids) - decodes
        return output

    def __getattr__(self, name: str):
        return getattr(self._runtime, name)


def make_workload(tokenizer, options: Options, seed: int, token_range: tuple[int, int]) -> Workload:
    rng = random.Random(seed)

    def text(count: int) -> str:
        token_ids = [rng.randrange(*token_range) for _ in range(count)]
        return tokenizer.decode(tokenizer.encode(tokenizer.decode(token_ids))[:count])

    def exponential(mean: float) -> float:
        return rng.expovariate(1 / mean) if mean > 0 else 0.0

    users = []
    start = 0.0
    for _ in range(options.users):
        users.append(
            User(
                start=start,
                messages=[text(options.user_tokens) for _ in range(options.turns)],
                think_times=[exponential(options.mean_think_time) for _ in range(options.turns)],
            )
        )
        start += exponential(options.mean_start_gap)
    return Workload(system=text(options.system_tokens), users=users)


def common_prefix(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def run_turn(thread: EngineThread, prompt: list[int], params: SamplingParams):
    results: queue.Queue = queue.Queue()
    submitted = time.perf_counter()
    thread.submit(prompt, params, lambda result: results.put((time.perf_counter(), result)))

    text, token_ids, first = "", [], None
    while True:
        now, result = results.get()
        if isinstance(result, Exception):
            raise result
        first = now if first is None else first
        text += result.new_text
        token_ids += result.new_token_ids
        if result.finished:
            return text, token_ids, result, first - submitted, now - first


def run_user(
    thread: EngineThread,
    tokenizer,
    tokenizer_lock: threading.Lock,
    system: str,
    user: User,
    options: Options,
    max_model_len: int,
    began: float,
) -> list[Turn]:
    def render(messages: list[dict]) -> list[int]:
        with tokenizer_lock:
            return tokenizer.apply_chat(messages)

    params = SamplingParams(temperature=0, max_tokens=options.max_tokens)
    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": user.messages[0]})
    prompt = render(messages)
    turns = []
    time.sleep(max(0.0, began + user.start - time.perf_counter()))

    for number in range(options.turns):
        if len(prompt) + options.max_tokens > max_model_len:
            break
        text, reply_ids, last, first_token, decode_time = run_turn(thread, prompt, params)
        finished = time.perf_counter()

        next_message = user.messages[(number + 1) % options.turns]
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": next_message})
        next_prompt = render(messages)
        turns.append(
            Turn(
                number=number + 1,
                text=text,
                prompt_tokens=last.prompt_tokens,
                completion_tokens=last.completion_tokens,
                time_to_first_token=first_token,
                decode_time=decode_time,
                matching_tokens=max(
                    0, common_prefix(prompt + reply_ids, next_prompt) - len(prompt)
                ),
            )
        )
        prompt = next_prompt
        if number + 1 < options.turns:
            time.sleep(max(0.0, finished + user.think_times[number] - time.perf_counter()))
    return turns


def run_workload(engine: LLMEngine, tokenizer, workload: Workload, options: Options) -> dict:
    counting = CountingRuntime(engine.runtime)
    engine.runtime = counting
    thread = EngineThread(engine)
    thread.start()
    lock = threading.Lock()
    began = time.perf_counter()
    try:
        with ThreadPoolExecutor(options.users) as pool:
            conversations = list(
                pool.map(
                    lambda user: run_user(
                        thread,
                        tokenizer,
                        lock,
                        workload.system,
                        user,
                        options,
                        engine.config.max_model_len,
                        began,
                    ),
                    workload.users,
                )
            )
        elapsed = time.perf_counter() - began
    finally:
        thread.stop()

    turns = [turn for conversation in conversations for turn in conversation]
    stats = thread.stats()
    replies = [turn for turn in turns if turn.completion_tokens > 0]
    by_number: dict[int, list[float]] = {}
    for turn in turns:
        by_number.setdefault(turn.number, []).append(turn.time_to_first_token)
    output_tokens = sum(turn.completion_tokens for turn in turns)

    return {
        "elapsed_seconds": elapsed,
        "time_to_first_token_seconds": {
            str(number): statistics.median(values) for number, values in sorted(by_number.items())
        },
        "time_per_output_token_seconds": statistics.median(
            [t.decode_time / (t.completion_tokens - 1) for t in turns if t.completion_tokens > 1]
            or [0.0]
        ),
        "output_tokens_per_second": output_tokens / elapsed,
        "output_tokens": output_tokens,
        "prompt_tokens": sum(turn.prompt_tokens for turn in turns),
        "prefill_tokens_computed": counting.prefill_tokens,
        "prefix_tokens_reused": stats["reused_tokens"],
        "evictions": stats["num_evictions"],
        "preemptions": stats["num_preemptions"],
        "retokenization_mismatch_rate": statistics.mean(
            [turn.matching_tokens < turn.completion_tokens for turn in replies] or [0]
        ),
        "median_matching_share_of_reply": statistics.median(
            [turn.matching_tokens / turn.completion_tokens for turn in replies] or [1.0]
        ),
        "replies": [[turn.text for turn in conversation] for conversation in conversations],
    }


def percentile_90(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, -(-9 * len(ordered) // 10) - 1)]


def summarize(runs: list[dict]) -> dict:
    def summary(values: list[float]) -> dict:
        return {"median": statistics.median(values), "p90": percentile_90(values)}

    result = {
        key: summary([run[key] for run in runs])
        for key, value in runs[0].items()
        if isinstance(value, (int, float))
    }
    numbers = set.intersection(*(set(run["time_to_first_token_seconds"]) for run in runs))
    result["time_to_first_token_seconds"] = {
        number: summary([run["time_to_first_token_seconds"][number] for run in runs])
        for number in sorted(numbers, key=int)
    }
    return result


def benchmark(
    make_engine: Callable[[bool], LLMEngine],
    tokenizer,
    options: Options,
    token_range: tuple[int, int],
) -> dict:
    runs: dict[str, list[dict]] = {"off": [], "on": []}
    identical, total = 0, 0

    for number in range(options.warmup_runs + options.runs):
        workload = make_workload(tokenizer, options, options.seed + number, token_range)
        results = {}
        for setting in ("off", "on"):
            engine = make_engine(setting == "on")
            results[setting] = run_workload(engine, tokenizer, workload, options)
            del engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        off, on = (results[setting].pop("replies") for setting in ("off", "on"))
        warmup = number < options.warmup_runs
        print(f"run {number + 1}{' (warm-up)' if warmup else ''}: ", end="")
        print({key: round(value["elapsed_seconds"], 2) for key, value in results.items()})
        if warmup:
            continue
        for first, second in zip(off, on, strict=True):
            identical += sum(a == b for a, b in zip(first, second, strict=False))
            total += max(len(first), len(second))
        for setting, result in results.items():
            runs[setting].append(result)

    return {
        "options": asdict(options),
        "identical_replies_share": identical / total,
        "summary": {setting: summarize(results) for setting, results in runs.items()},
        "runs": runs,
    }


def command_output(*command: str) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cpu_name(path: Path = Path("/proc/cpuinfo")) -> str:
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    name = fields.get("model name", "unknown")
    if name == "unknown" and "vendor_id" in fields:
        return f"{fields['vendor_id']} family {fields['cpu family']} model {fields['model']}"
    return name


def environment(config: EngineConfig) -> dict:
    cuda = config.device == "cuda"
    return {
        "commit": os.environ.get("CROWDSERVE_COMMIT")
        or command_output("git", "rev-parse", "--short", "HEAD")
        or "unknown",
        "date": str(datetime.now(UTC).date()),
        "device": config.device,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "driver": command_output(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
        )
        if cuda
        else None,
        "cuda": torch.version.cuda if cuda else None,
        "cpu": cpu_name(),
        "pytorch": torch.__version__,
        "triton": triton.__version__ if triton_available() else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": {key: value for key, value in asdict(config).items() if key != "model_path"},
    }


def report(results: dict) -> str:
    env, options = results["environment"], results["options"]
    off, on = results["summary"]["off"], results["summary"]["on"]
    rows = []

    def row(name: str, key: str, scale: float = 1, digits: int = 1) -> None:
        cells = [
            f"{summary[key]['median'] * scale:.{digits}f} | {summary[key]['p90'] * scale:.{digits}f}"
            for summary in (off, on)
        ]
        rows.append(f"| {name} | {' | '.join(cells)} |")

    first_off = off["time_to_first_token_seconds"]
    first_on = on["time_to_first_token_seconds"]
    for number in first_off:
        if number in first_on:
            cells = [
                f"{value['median'] * 1000:.1f} | {value['p90'] * 1000:.1f}"
                for value in (first_off[number], first_on[number])
            ]
            rows.append(f"| Time to first token, turn {number} (ms) | {' | '.join(cells)} |")
    row("Time per output token (ms)", "time_per_output_token_seconds", 1000, 2)
    row("Output tokens per second", "output_tokens_per_second")
    row("Prompt tokens computed", "prefill_tokens_computed", digits=0)
    row("Prompt tokens reused", "prefix_tokens_reused", digits=0)
    row("Evictions", "evictions", digits=0)
    row("Preemptions", "preemptions", digits=0)
    row("Replies that encode to other tokens (%)", "retokenization_mismatch_rate", 100)
    row("Median matching share of a reply (%)", "median_matching_share_of_reply", 100)

    lines = [
        "# Multi-turn chat, reply caching off and on",
        "",
        f"- Commit: `{env['commit']}`",
        f"- GPU: {env['gpu']}, driver {env['driver']}, CUDA {env['cuda']} (device `{env['device']}`)",
        f"- PyTorch {env['pytorch']}, Triton {env['triton']}",
        f"- Blocks: {env['config']['num_blocks']}, dtype `{env['config']['dtype']}`",
        (
            f"- Workload: {options['users']} users, {options['turns']} turns, "
            f"max_tokens {options['max_tokens']}, seed {options['seed']}"
        ),
        f"- Runs: {options['warmup_runs']} warm-ups, {options['runs']} measured",
        f"- Replies identical in both settings: {results['identical_replies_share'] * 100:.1f}%",
        "",
        "| Measure | Off, median | Off, p90 | On, median | On, p90 |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        (
            "User messages are random tokens, so the replies and their mismatch rate are not typical"
            " of real chats."
        ),
    ]
    return "\n".join(lines) + "\n"


def write_results(results: dict, directory: Path) -> Path:
    env = results["environment"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{env['date']}-{env['commit']}-multi-turn-reply-caching.md"
    path.write_text(report(results), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    from crowdserve.tokenizer import Tokenizer

    defaults = Options()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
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
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.85)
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
    model = load_model(config)
    tokenizer = Tokenizer(args.model)

    def make_engine(reply_caching: bool) -> LLMEngine:
        nonlocal config
        engine = LLMEngine(replace(config, enable_reply_caching=reply_caching), model=model)
        config = replace(config, num_blocks=engine.num_blocks)
        return engine

    token_range = (1000, tokenizer.tokenizer.vocab_size)
    results = benchmark(make_engine, tokenizer, options, token_range)
    results = {"environment": environment(config), **results}
    print(report(results))
    print(f"Saved {write_results(results, RESULTS_DIR)}")


if __name__ == "__main__":
    main()
