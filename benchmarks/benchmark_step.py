"""Where the time of one decode step goes (M11a, D-053)."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from benchmark_engine import (
    add_common_arguments,
    cell,
    config_from,
    engine_maker,
    fresh_engine,
    heading,
    prompt_maker,
    summarize,
    synchronize,
    table,
    write_results,
)
from benchmark_multi_turn import RESULTS_DIR, environment

import crowdserve.engine as engine_module
from crowdserve.engine import LLMEngine
from crowdserve.model.loader import load_model
from crowdserve.sampling import SamplingParams

STEP_PARTS = (
    "scheduling",
    "building and copying inputs",
    "launching the model",
    "waiting for the GPU",
    "sampling",
    "detokenizing and stop checks",
    "update",
    "rest",
)
WORTH_A_CHANGE = 0.1
OVERHEAD_LIMIT = 0.3


@dataclass
class Options:
    warmup_runs: int = 3
    runs: int = 5
    seed: int = 0
    concurrency: tuple[int, ...] = (1, 8, 32, 64)
    prompt_tokens: int = 512
    steps: int = 127
    profiled_steps: int = 32
    operations: int = 15


DEFAULTS = Options()


class TimedRuntime:
    def __init__(self, runtime, timed: Callable) -> None:
        self._runtime = runtime
        self.schedule = timed("scheduling", runtime.schedule)
        self.update = timed("update", runtime.update)

    def __getattr__(self, name: str):
        return getattr(self._runtime, name)


@contextmanager
def timed_parts(engine: LLMEngine) -> Iterator[dict[str, float]]:
    seconds: dict[str, float] = defaultdict(float)

    def timed(name: str, function: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            began = time.perf_counter()
            result = function(*args, **kwargs)
            synchronize()
            seconds[name] += time.perf_counter() - began
            return result

        return wrapper

    runtime, model = engine.runtime, engine.model
    original_inputs, original_sample = engine_module.to_model_inputs, engine_module.sample_batch

    def launching(function: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            began = time.perf_counter()
            logits = function(*args, **kwargs)
            launched = time.perf_counter()
            synchronize()
            seconds["launching the model"] += launched - began
            seconds["waiting for the GPU"] += time.perf_counter() - launched
            return logits

        return wrapper

    engine.runtime = TimedRuntime(runtime, timed)
    engine.model = launching(model)
    graphs = engine.decode_graphs
    if graphs is not None:
        graphs.load = timed("building and copying inputs", graphs.load)
        graphs.replay = launching(graphs.replay)
    engine._advance = timed("detokenizing and stop checks", engine._advance)
    engine_module.to_model_inputs = timed("building and copying inputs", original_inputs)
    engine_module.sample_batch = timed("sampling", original_sample)
    try:
        yield seconds
    finally:
        engine.runtime, engine.model = runtime, model
        del engine._advance
        if graphs is not None:
            del graphs.load, graphs.replay
        engine_module.to_model_inputs = original_inputs
        engine_module.sample_batch = original_sample


@contextmanager
def decoding(engine: LLMEngine, prompts: list[list[int]], steps: int) -> Iterator[None]:
    params = SamplingParams(temperature=0, max_tokens=steps + len(prompts) + 1, ignore_eos=True)
    request_ids = [engine.add_request(prompt, params) for prompt in prompts]
    waiting = set(request_ids)
    while waiting:
        waiting -= {output.request_id for output in engine.step()}
    synchronize()
    try:
        yield
    finally:
        for request_id in request_ids:
            engine.abort(request_id)


def timed_steps(engine: LLMEngine, requests: int, steps: int) -> list[float]:
    seconds = []
    for _ in range(steps):
        began = time.perf_counter()
        outputs = engine.step()
        seconds.append(time.perf_counter() - began)
        if len(outputs) != requests:
            raise RuntimeError(f"expected {requests} requests in a step, got {len(outputs)}")
    return seconds


def busy_seconds(kernels: list[dict]) -> float:
    total, end = 0.0, float("-inf")
    for kernel in sorted(kernels, key=lambda event: event["ts"]):
        stop = kernel["ts"] + kernel["dur"]
        total += max(0.0, stop - max(end, kernel["ts"]))
        end = max(end, stop)
    return total / 1e6


def profile_steps(engine: LLMEngine, requests: int, options: Options) -> dict:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if engine.device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profiler:
        timed_steps(engine, requests, options.profiled_steps)
        synchronize()

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        profiler.export_chrome_trace(str(path))
        events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    if engine.device.type == "cuda" and not kernels:
        raise RuntimeError("the profiler reported no GPU kernels, so GPU time cannot be measured")

    steps = options.profiled_steps
    by_name: dict[str, list[float]] = defaultdict(list)
    for kernel in kernels:
        by_name[kernel["name"]].append(kernel["dur"])
    slowest = sorted(by_name.items(), key=lambda item: -sum(item[1]))[: options.operations]
    operations = sorted(profiler.key_averages(), key=lambda event: -event.self_cpu_time_total)
    return {
        "gpu_busy_seconds_per_step": busy_seconds(kernels) / steps if kernels else None,
        "kernels_per_step": len(kernels) / steps,
        "kernels": [
            {
                "name": name,
                "milliseconds_per_step": sum(durations) / steps / 1000,
                "calls_per_step": len(durations) / steps,
            }
            for name, durations in slowest
        ],
        "operations": [
            {
                "name": event.key,
                "milliseconds_per_step": event.self_cpu_time_total / steps / 1000,
                "calls_per_step": event.count / steps,
            }
            for event in operations[: options.operations]
        ],
    }


def benchmark(engine: LLMEngine, tokenizer, options: Options, token_range: tuple[int, int]) -> list:
    results = []
    first_profiled = (options.steps - options.profiled_steps) // 2
    makers = {
        concurrency: prompt_maker(
            tokenizer, random.Random(f"{options.seed} {concurrency}"), token_range
        )
        for concurrency in options.concurrency
    }

    def decoding_requests(concurrency: int, steps: int):
        prompts = [makers[concurrency](options.prompt_tokens) for _ in range(concurrency)]
        return decoding(engine, prompts, steps)

    for concurrency in options.concurrency:
        steps, windows, splits = [], [], []
        for number in range(options.warmup_runs + options.runs):
            with decoding_requests(concurrency, options.steps):
                seconds = timed_steps(engine, concurrency, options.steps)
            with (
                decoding_requests(concurrency, options.steps),
                timed_parts(engine) as parts,
            ):
                split_total = sum(timed_steps(engine, concurrency, options.steps))
            if number < options.warmup_runs:
                continue
            window = seconds[first_profiled : first_profiled + options.profiled_steps]
            steps.append({"step_seconds": statistics.mean(seconds)})
            windows.append(statistics.mean(window))
            split = {name: parts[name] / options.steps for name in STEP_PARTS[:-1]}
            split["rest"] = split_total / options.steps - sum(split.values())
            splits.append(split)

        split = summarize(splits)
        total = sum(split[name]["median"] for name in STEP_PARTS)
        results.append(
            {
                "concurrency": concurrency,
                "summary": summarize(steps),
                "parts": split,
                "shares": {name: split[name]["median"] / total for name in STEP_PARTS},
                "synchronized_step_seconds": total,
                "profiled_step_seconds": statistics.median(windows),
                "runs": {"steps": steps, "parts": splits},
            }
        )
        print(f"{concurrency} requests: timed", flush=True)

    for entry in results:
        concurrency = entry["concurrency"]
        with decoding_requests(concurrency, first_profiled + options.profiled_steps):
            timed_steps(engine, concurrency, first_profiled)
            entry["profile"] = profile_steps(engine, concurrency, options)
        busy = entry["profile"]["gpu_busy_seconds_per_step"]
        step = entry["profiled_step_seconds"]
        entry["overhead_share"] = None if busy is None else 1 - busy / step
        print(f"{concurrency} requests: profiled", flush=True)
    return results


def keep_profiler_loaded() -> None:
    """PyTorch's own workaround: restarting CUPTI can crash a process that uses CUDA Graphs."""
    os.environ["DISABLE_CUPTI_LAZY_REINIT"] = "1"
    os.environ["TEARDOWN_CUPTI"] = "0"


def parts_worth_a_change(entries: list[dict]) -> list[str]:
    return [
        name
        for name in STEP_PARTS
        if any(
            entry["shares"][name] >= WORTH_A_CHANGE
            for entry in entries
            if entry["concurrency"] in (8, 32)
        )
    ]


def graphs_summary(engine: LLMEngine) -> dict | None:
    graphs = engine.decode_graphs
    if graphs is None:
        return None
    return {
        "count": len(graphs.sizes),
        "recording_seconds": graphs.recording_seconds,
        "memory_bytes": graphs.memory_bytes,
    }


def report(results: dict) -> str:
    entries, options = results["steps"], results["options"]
    lines = heading("Time of one decode step", results["environment"], options)
    graphs = results["graphs"]
    if graphs is None:
        lines += ["CUDA Graphs: off.", ""]
    else:
        lines += [
            (
                f"CUDA Graphs: on. Recording {graphs['count']} graphs took "
                f"{graphs['recording_seconds']:.1f} s and {graphs['memory_bytes'] / 1e6:.0f} MB."
            ),
            "",
        ]
    lines += [
        (
            f"{options['prompt_tokens']} prompt tokens, {options['steps']} steps per run that only "
            "decode. The parts are measured with a synchronization after each one, so their sum "
            "differs a little from the real step."
        ),
        "",
    ]
    columns = ["Time per step (ms)", *(f"{entry['concurrency']} requests" for entry in entries)]
    rows = [["**whole step**", *(cell(e["summary"], "step_seconds", 1000, 2) for e in entries)]]
    for name in STEP_PARTS:
        values = [
            f"{entry['parts'][name]['median'] * 1000:.2f} ({entry['shares'][name] * 100:.0f}%)"
            for entry in entries
        ]
        rows.append([name, *values])
    rows.append(
        ["sum of the parts", *(f"{e['synchronized_step_seconds'] * 1000:.2f}" for e in entries)]
    )
    if all(entry["overhead_share"] is not None for entry in entries):
        busy = [entry["profile"]["gpu_busy_seconds_per_step"] * 1000 for entry in entries]
        rows.append(["GPU busy (profiler)", *(f"{value:.2f}" for value in busy)])
        rows.append(
            ["CPU and launch overhead", *(f"{e['overhead_share'] * 100:.0f}%" for e in entries)]
        )
        rows.append(
            ["GPU kernels per step", *(f"{e['profile']['kernels_per_step']:.0f}" for e in entries)]
        )
    lines += table(columns, rows)
    lines += ["The brackets after a part give its share of the sum of the parts.", ""]

    worth = ", ".join(parts_worth_a_change(entries)) or "none"
    lines += [f"Parts with at least 10% at 8 or 32 requests: {worth}.", ""]
    for entry in entries:
        if entry["concurrency"] == 8 and entry["overhead_share"] is not None:
            answer = "yes" if entry["overhead_share"] > OVERHEAD_LIMIT else "no"
            lines += [f"Asks for CUDA Graphs (overhead above 30% at 8 requests): {answer}.", ""]

    for entry in entries:
        for title, key in (("CPU operations", "operations"), ("GPU kernels", "kernels")):
            if entry["profile"][key]:
                lines += [f"## {title}, {entry['concurrency']} requests", ""]
                rows = [
                    [
                        f"`{item['name'][:80].replace('|', '/')}`",
                        f"{item['milliseconds_per_step']:.3f}",
                        f"{item['calls_per_step']:.0f}",
                    ]
                    for item in entry["profile"][key]
                ]
                lines += table(["Name", "ms per step", "Calls per step"], rows)
    lines += ["The profiler slows the CPU down, so its CPU times are for comparing operations.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from crowdserve.tokenizer import Tokenizer

    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    args = parser.parse_args(argv)

    keep_profiler_loaded()
    config = config_from(args)
    options = replace(DEFAULTS, warmup_runs=args.warmup_runs, runs=args.runs, seed=args.seed)
    tokenizer = Tokenizer(args.model)
    token_range = (1000, tokenizer.tokenizer.vocab_size)
    with fresh_engine(engine_maker(config, load_model(config))) as engine:
        graphs = graphs_summary(engine)
        steps = benchmark(engine, tokenizer, options, token_range)

    results = {"environment": environment(config), "options": asdict(options)}
    results |= {"graphs": graphs, "steps": steps}
    text = report(results)
    print(text)
    print(f"Saved {write_results(results, 'decode-step', text, RESULTS_DIR)}")


if __name__ == "__main__":
    main()
