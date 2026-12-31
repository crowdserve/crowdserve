"""Concurrency sweep, prefix-cache scenarios and comparisons inside the project (M11a, D-053)."""

from __future__ import annotations

import argparse
import gc
import json
import queue
import random
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch
from benchmark_multi_turn import RESULTS_DIR, environment, percentile_90

import crowdserve.kernels.paged_attention as kernels
from crowdserve import _runtime
from crowdserve.config import EngineConfig
from crowdserve.engine import LLMEngine
from crowdserve.engine_thread import EngineThread
from crowdserve.model.loader import load_model
from crowdserve.reference import allocator as python_allocator
from crowdserve.reference import prefix_cache as python_prefix_cache
from crowdserve.sampling import SamplingParams

PARTS = ("sweep", "mixed", "hugging-face", "prefix-cache", "runtime")
COUNTERS = ("prefix_cache_queries", "prefix_cache_hits", "reused_tokens", "num_evictions")
COUNTERS += ("num_preemptions",)

MakeEngine = Callable[..., LLMEngine]
NewPrompt = Callable[[int], list[int]]


@dataclass
class Options:
    warmup_runs: int = 3
    runs: int = 5
    seed: int = 0
    concurrency: tuple[int, ...] = (1, 8, 32, 64)
    requests_per_client: int = 4
    prompt_tokens: int = 512
    output_tokens: int = 128
    mixed_concurrency: int = 32
    long_prompt_tokens: int = 2048
    prefix_tokens: int = 1024
    own_tokens: int = 64
    prefix_output_tokens: int = 16
    prefix_requests: int = 16
    pressure_requests: int = 128
    pressure_blocks: int = 512
    concurrent_requests: int = 32


DEFAULTS = Options()


@dataclass
class Record:
    prompt_tokens: int
    submitted: float
    outputs: list[float] = field(default_factory=list)


@dataclass
class ClientsRun:
    records: list[Record]
    counters: dict[str, int]
    peak_gpu_memory_bytes: int | None

    @property
    def elapsed(self) -> float:
        began = min(record.submitted for record in self.records)
        return max(record.outputs[-1] for record in self.records) - began


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def prompt_maker(tokenizer, rng: random.Random, token_range: tuple[int, int]) -> NewPrompt:
    def new_prompt(count: int) -> list[int]:
        token_ids: list[int] = []
        while len(token_ids) < count:
            random_ids = [rng.randrange(*token_range) for _ in range(count)]
            token_ids += tokenizer.encode(tokenizer.decode(random_ids))
        return token_ids[:count]

    return new_prompt


def run_clients(
    engine: LLMEngine, clients: list[list[list[int]]], output_tokens: int
) -> ClientsRun:
    params = SamplingParams(temperature=0, max_tokens=output_tokens, ignore_eos=True)
    thread = EngineThread(engine)
    records: list[Record] = []
    finished_clients: queue.Queue[Exception | None] = queue.Queue()

    def send_next(prompts: Iterator[list[int]]) -> None:
        prompt = next(prompts, None)
        if prompt is None:
            finished_clients.put(None)
            return
        record = Record(len(prompt), time.perf_counter())
        records.append(record)

        def on_output(result) -> None:
            if isinstance(result, Exception):
                finished_clients.put(result)
                return
            record.outputs.append(time.perf_counter())
            if not result.finished:
                return
            if len(record.outputs) != output_tokens:
                finished_clients.put(
                    RuntimeError(f"expected {output_tokens} tokens, got {len(record.outputs)}")
                )
                return
            send_next(prompts)

        thread.submit(prompt, params, on_output)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = engine.stats()
    thread.start()
    try:
        for prompts in clients:
            send_next(iter(prompts))
        for _ in clients:
            error = finished_clients.get()
            if error is not None:
                raise error
    finally:
        thread.stop()

    after = engine.stats()
    peak = torch.cuda.max_memory_allocated() if engine.device.type == "cuda" else None
    return ClientsRun(records, {key: after[key] - before[key] for key in COUNTERS}, peak)


def measure(run: ClientsRun) -> dict[str, float]:
    first = [record.outputs[0] - record.submitted for record in run.records]
    per_token = [
        (record.outputs[-1] - record.outputs[0]) / (len(record.outputs) - 1)
        for record in run.records
        if len(record.outputs) > 1
    ] or [0.0]
    gaps = [
        later - earlier
        for record in run.records
        for earlier, later in zip(record.outputs, record.outputs[1:], strict=False)
    ] or [0.0]
    queries = run.counters["prefix_cache_queries"]
    result = {
        "ttft_p50_seconds": statistics.median(first),
        "ttft_p90_seconds": percentile_90(first),
        "tpot_p50_seconds": statistics.median(per_token),
        "tpot_p90_seconds": percentile_90(per_token),
        "token_gap_p50_seconds": statistics.median(gaps),
        "token_gap_p99_seconds": percentile(gaps, 0.99),
        "output_tokens_per_second": sum(len(record.outputs) for record in run.records)
        / run.elapsed,
        "prompt_tokens": sum(record.prompt_tokens for record in run.records),
        "hit_rate": run.counters["prefix_cache_hits"] / queries if queries else 0.0,
        **run.counters,
    }
    if run.peak_gpu_memory_bytes is not None:
        result["peak_gpu_memory_bytes"] = run.peak_gpu_memory_bytes
    return result


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        key: {
            "median": statistics.median([run[key] for run in runs]),
            "p90": percentile_90([run[key] for run in runs]),
        }
        for key in runs[0]
    }


def repeat(options: Options, run: Callable[[int], dict]) -> list[dict]:
    results = [run(options.seed + n) for n in range(options.warmup_runs + options.runs)]
    return results[options.warmup_runs :]


@contextmanager
def fresh_engine(make_engine: MakeEngine, **changes) -> Iterator[LLMEngine]:
    engine = make_engine(**changes)
    try:
        yield engine
    finally:
        engine.decode_graphs = None
        engine.kv_cache = None
        release_gpu_memory()


def release_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def attention(kernel: str) -> Iterator[None]:
    installed = kernels.triton
    if kernel == "reference":
        kernels.triton = None
    try:
        yield
    finally:
        kernels.triton = installed


def sweep_run(
    engine: LLMEngine,
    tokenizer,
    options: Options,
    token_range: tuple[int, int],
    concurrency: int,
    lengths: tuple[int, ...],
) -> list[dict]:
    def run(seed: int) -> dict:
        rng = random.Random(f"{seed} {concurrency}")
        new_prompt = prompt_maker(tokenizer, rng, token_range)
        clients = [
            [
                new_prompt(lengths[(client + number) % len(lengths)])
                for number in range(options.requests_per_client)
            ]
            for client in range(concurrency)
        ]
        return measure(run_clients(engine, clients, options.output_tokens))

    return repeat(options, run)


def sweep_points(
    make_engine: MakeEngine,
    tokenizer,
    options: Options,
    token_range: tuple[int, int],
    kernel: str,
) -> list[dict]:
    points = []
    with attention(kernel), fresh_engine(make_engine) as engine:
        for concurrency in options.concurrency:
            runs = sweep_run(
                engine, tokenizer, options, token_range, concurrency, (options.prompt_tokens,)
            )
            speed = summarize(runs)
            points.append(
                {"attention": kernel, "concurrency": concurrency, "summary": speed, "runs": runs}
            )
            print(
                f"sweep, {kernel} attention, {concurrency} clients: "
                f"TTFT {cell(speed, 'ttft_p50_seconds', 1000, 2)} ms, "
                f"TPOT {cell(speed, 'tpot_p50_seconds', 1000, 2)} ms, "
                f"{cell(speed, 'output_tokens_per_second')} tokens/s",
                flush=True,
            )
    return points


def sweep(
    make_engine: MakeEngine, tokenizer, options: Options, token_range: tuple[int, int], cuda: bool
) -> dict:
    if cuda and not kernels.triton_available():
        raise RuntimeError("the sweep compares Triton with reference attention: install Triton")
    results: dict = {"sweep": []}
    for kernel in ("triton", "reference") if cuda else ("reference",):
        results["sweep"] += sweep_points(make_engine, tokenizer, options, token_range, kernel)
    return results


def mixed_prompts(
    make_engine: MakeEngine, tokenizer, options: Options, token_range: tuple[int, int]
) -> dict:
    with fresh_engine(make_engine) as engine:
        lengths = (options.prompt_tokens, options.long_prompt_tokens)
        runs = sweep_run(
            engine, tokenizer, options, token_range, options.mixed_concurrency, lengths
        )
    summary = summarize(runs)
    ratio = summary["token_gap_p99_seconds"]["median"] / summary["token_gap_p50_seconds"]["median"]
    results = {
        "concurrency": options.mixed_concurrency,
        "p99_gap_over_median": ratio,
        "asks_for_chunked_prefill": ratio > 2,
        "summary": summary,
        "runs": runs,
    }
    print("mixed prompt lengths: done", flush=True)
    return {"mixed": results}


def hugging_face(
    path: str, config: EngineConfig, tokenizer, options: Options, token_range: tuple[int, int]
) -> dict:
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, config.dtype)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(config.device).eval()
    results = []
    for batch in options.concurrency:

        def run(seed: int, batch: int = batch) -> dict:
            new_prompt = prompt_maker(tokenizer, random.Random(seed), token_range)
            prompts = [new_prompt(options.prompt_tokens) for _ in range(batch)]
            input_ids = torch.tensor(prompts, device=config.device)
            synchronize()
            began = time.perf_counter()
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    min_new_tokens=options.output_tokens,
                    max_new_tokens=options.output_tokens,
                    pad_token_id=0,
                )
            synchronize()
            elapsed = time.perf_counter() - began
            generated = output.shape[1] - input_ids.shape[1]
            if generated != options.output_tokens:
                raise RuntimeError(f"expected {options.output_tokens} tokens, got {generated}")
            return {"output_tokens_per_second": batch * generated / elapsed}

        runs = repeat(options, run)
        results.append({"batch": batch, "summary": summarize(runs), "runs": runs})
        print(f"Hugging Face generate(), batch {batch}: done", flush=True)
    return {"hugging_face": results}


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def prefix_scenarios(
    make_engine: MakeEngine, options: Options, new_prompt: NewPrompt, rng: random.Random, on: bool
) -> dict[str, dict]:
    count, length = options.prefix_requests, options.prefix_tokens
    results = {}

    def with_shared_prefix(number: int) -> list[list[int]]:
        return [prefix + new_prompt(options.own_tokens) for _ in range(number)]

    def one_by_one(engine: LLMEngine, prompts: list[list[int]]) -> dict:
        return measure(run_clients(engine, [prompts], options.prefix_output_tokens))

    def at_once(engine: LLMEngine, prompts: list[list[int]]) -> dict:
        clients = [[prompt] for prompt in prompts]
        return measure(run_clients(engine, clients, options.prefix_output_tokens))

    with fresh_engine(make_engine, enable_prefix_caching=on) as engine:
        cold = [new_prompt(length) for _ in range(count)]
        results["cold"] = one_by_one(engine, cold)
        results["identical"] = one_by_one(engine, [cold[0]] * count)
        prefix = new_prompt(length)
        results["shared"] = one_by_one(engine, with_shared_prefix(count))
        results["unrelated"] = one_by_one(engine, [new_prompt(length) for _ in range(count)])

    with fresh_engine(
        make_engine, enable_prefix_caching=on, num_blocks=options.pressure_blocks
    ) as engine:
        prompts = [new_prompt(length) for _ in range(count)]
        order = [rng.choice(prompts) for _ in range(options.pressure_requests)]
        results["pressure"] = one_by_one(engine, order)

    with fresh_engine(make_engine, enable_prefix_caching=on) as engine:
        prefix = new_prompt(length)
        for state in ("empty", "warm"):
            prompts = with_shared_prefix(options.concurrent_requests)
            results[f"concurrent, {state} cache"] = at_once(engine, prompts)
    return results


def prefix_cache(
    make_engine: MakeEngine, tokenizer, options: Options, token_range: tuple[int, int]
) -> dict:
    runs: dict[str, dict[str, list[dict]]] = {}
    for number in range(options.warmup_runs + options.runs):
        for setting in ("off", "on"):
            rng = random.Random(options.seed + number)
            new_prompt = prompt_maker(tokenizer, rng, token_range)
            scenarios = prefix_scenarios(make_engine, options, new_prompt, rng, setting == "on")
            if number >= options.warmup_runs:
                for name, result in scenarios.items():
                    runs.setdefault(name, {"off": [], "on": []})[setting].append(result)
        print(f"prefix-cache scenarios, run {number + 1}: done", flush=True)
    return {
        "prefix_cache": [
            {"scenario": name, "caching": setting, "summary": summarize(results), "runs": results}
            for name, settings in runs.items()
            for setting, results in settings.items()
        ]
    }


def runtime_speed(options: Options, seconds: float = 0.2) -> dict:
    block_size, blocks = 16, options.prefix_tokens // 16
    implementations = {
        "C++": (_runtime.BlockPool, _runtime.BlockAllocator, _runtime.PrefixCache),
        "Python": (
            python_allocator.BlockPool,
            python_allocator.BlockAllocator,
            python_prefix_cache.PrefixCache,
        ),
    }

    def operations_per_second(operation: Callable[[], object]) -> float:
        count, began = 0, time.perf_counter()
        while (elapsed := time.perf_counter() - began) < seconds:
            for _ in range(10):
                operation()
            count += 10
        return count / elapsed

    results = []
    for name, (pool_type, allocator_type, cache_type) in implementations.items():
        pool = pool_type(4 * blocks)
        allocator = allocator_type(pool)
        cache = cache_type(pool, 1)
        tokens = [random.Random(options.seed).randrange(1000) for _ in range(blocks * block_size)]
        parent, parent_generation = python_prefix_cache.ROOT_PARENT_ID, 0
        for index, block in enumerate(allocator.allocate(blocks)):
            block_tokens = tokens[index * block_size : (index + 1) * block_size]
            if not cache.register_block(block, parent, parent_generation, block_tokens):
                raise RuntimeError("the prefix cache refused a block")
            parent, parent_generation = block, pool.generation(block)
        if len(cache.match(tokens)) != blocks:
            raise RuntimeError("the prefix cache did not find the whole prompt")

        def run(_: int, allocator=allocator, cache=cache, tokens=tokens) -> dict:
            return {
                "allocate_and_free_per_second": operations_per_second(
                    lambda: allocator.free(allocator.allocate(blocks))
                ),
                "prefix_lookups_per_second": operations_per_second(lambda: cache.match(tokens)),
            }

        runs = repeat(options, run)
        results.append({"implementation": name, "summary": summarize(runs), "runs": runs})
    print("C++ and Python runtime: done", flush=True)
    return {"runtime": {"blocks": blocks, "implementations": results}}


def cell(summary: dict, key: str, scale: float = 1, digits: int = 1) -> str:
    value = summary[key]
    return f"{value['median'] * scale:,.{digits}f} ({value['p90'] * scale:,.{digits}f})"


def table(columns: list[str], rows: list[list[object]], text_columns: int = 1) -> list[str]:
    align = ["---"] * text_columns + ["---:"] * (len(columns) - text_columns)
    lines = [columns, align, *rows]
    return ["| " + " | ".join(str(value) for value in line) + " |" for line in lines] + [""]


def heading(title: str, env: dict, options: dict) -> list[str]:
    return [
        f"# {title}",
        "",
        f"- Commit: `{env['commit']}`",
        f"- GPU: {env['gpu']}, driver {env['driver']}, CUDA {env['cuda']} (device `{env['device']}`)",
        f"- CPU: {env['cpu']}",
        f"- PyTorch {env['pytorch']}, Triton {env['triton']}, dtype `{env['config']['dtype']}`",
        (
            f"- Runs: {options['warmup_runs']} warm-ups, {options['runs']} measured, "
            f"seed {options['seed']}"
        ),
        "",
        "Values are the median over runs, with the p90 over runs in brackets.",
        "",
    ]


def report(results: dict) -> str:
    options = results["options"]
    lines = heading("Engine benchmark", results["environment"], options)

    if "sweep" in results:
        lines += [
            "## Concurrency sweep",
            "",
            (
                f"{options['prompt_tokens']} prompt tokens, {options['output_tokens']} output "
                f"tokens, {options['requests_per_client']} requests per client, one after another."
            ),
            "",
        ]
        columns = ["Attention", "Clients", "TTFT p50 (ms)", "TTFT p90 (ms)", "TPOT p50 (ms)"]
        columns += ["TPOT p90 (ms)", "Output tokens/s"]
        rows = []
        for entry in results["sweep"]:
            summary = entry["summary"]
            row = [entry["attention"], entry["concurrency"]]
            for key in ("ttft_p50", "ttft_p90", "tpot_p50", "tpot_p90"):
                row.append(cell(summary, f"{key}_seconds", 1000, 2))
            rows.append([*row, cell(summary, "output_tokens_per_second")])
        lines += table(columns, rows)

    if "mixed" in results:
        mixed = results["mixed"]
        summary = mixed["summary"]
        answer = "yes" if mixed["asks_for_chunked_prefill"] else "no"
        lines += [
            "## Mixed prompt lengths",
            "",
            (
                f"Mixed prompts ({options['prompt_tokens']} and {options['long_prompt_tokens']} "
                f"tokens, {mixed['concurrency']} clients): token gap median "
                f"{cell(summary, 'token_gap_p50_seconds', 1000, 2)} ms, p99 "
                f"{cell(summary, 'token_gap_p99_seconds', 1000, 2)} ms, "
                f"{mixed['p99_gap_over_median']:.1f} times the median. "
                f"Asks for chunked prefill (more than 2 times): {answer}."
            ),
            "",
        ]

    if "hugging_face" in results:
        rows = [
            [entry["batch"], cell(entry["summary"], "output_tokens_per_second")]
            for entry in results["hugging_face"]
        ]
        lines += ["## Hugging Face `generate()`", ""]
        lines += table(["Batch", "Output tokens/s"], rows, 0)

    if "prefix_cache" in results:
        lines += [
            "## Prefix cache",
            "",
            (
                f"Prompts or shared prefixes of {options['prefix_tokens']} tokens, "
                f"{options['prefix_output_tokens']} output tokens. *pressure* has only "
                f"{options['pressure_blocks']} blocks."
            ),
            "",
        ]
        columns = ["Scenario", "Caching", "TTFT p50 (ms)", "TTFT p90 (ms)", "Hit rate (%)"]
        columns += ["Reused tokens", "Prompt tokens", "Evictions", "Output tokens/s"]
        rows = []
        for entry in results["prefix_cache"]:
            summary = entry["summary"]
            rows.append(
                [
                    entry["scenario"],
                    entry["caching"],
                    cell(summary, "ttft_p50_seconds", 1000, 2),
                    cell(summary, "ttft_p90_seconds", 1000, 2),
                    cell(summary, "hit_rate", 100, 0),
                    cell(summary, "reused_tokens", digits=0),
                    cell(summary, "prompt_tokens", digits=0),
                    cell(summary, "num_evictions", digits=0),
                    cell(summary, "output_tokens_per_second"),
                ]
            )
        lines += table(columns, rows, 2)

    if "runtime" in results:
        blocks = results["runtime"]["blocks"]
        columns = ["Runtime", f"Allocate and free {blocks} blocks (per s)"]
        columns += [f"Look up {blocks} cached blocks (per s)"]
        rows = [
            [
                entry["implementation"],
                cell(entry["summary"], "allocate_and_free_per_second", digits=0),
                cell(entry["summary"], "prefix_lookups_per_second", digits=0),
            ]
            for entry in results["runtime"]["implementations"]
        ]
        lines += ["## C++ and Python runtime", "", *table(columns, rows)]

    peaks = [
        entry["summary"]["peak_gpu_memory_bytes"]["median"]
        for entry in results.get("sweep", []) + results.get("prefix_cache", [])
        if "peak_gpu_memory_bytes" in entry["summary"]
    ]
    if peaks:
        lines += [f"Peak GPU memory, reserved KV cache included: {max(peaks) / 2**30:.1f} GiB.", ""]
    return "\n".join(lines)


def write_results(results: dict, name: str, text: str, directory: Path) -> Path:
    env = results["environment"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{env['date']}-{env['commit']}-{name}.md"
    path.write_text(text, encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return path


def engine_maker(config: EngineConfig, model) -> MakeEngine:
    default_blocks = config.num_blocks

    def make_engine(**changes) -> LLMEngine:
        nonlocal default_blocks
        engine = LLMEngine(
            replace(config, **({"num_blocks": default_blocks} | changes)), model=model
        )
        if "num_blocks" not in changes:
            default_blocks = engine.num_blocks
        return engine

    return make_engine


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup-runs", type=int, default=Options.warmup_runs)
    parser.add_argument("--runs", type=int, default=Options.runs)
    parser.add_argument("--seed", type=int, default=Options.seed)
    parser.add_argument("--num-blocks", type=int)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.85)


def config_from(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        model_path=args.model,
        device=args.device,
        num_blocks=args.num_blocks,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )


def main(argv: list[str] | None = None) -> None:
    from crowdserve.tokenizer import Tokenizer

    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    args = parser.parse_args(argv)

    config = config_from(args)
    options = replace(DEFAULTS, warmup_runs=args.warmup_runs, runs=args.runs, seed=args.seed)
    tokenizer = Tokenizer(args.model)
    token_range = (1000, tokenizer.tokenizer.vocab_size)
    results = {"environment": environment(config), "options": asdict(options)}

    if "runtime" in args.parts:
        results |= runtime_speed(options)
    if "hugging-face" in args.parts:
        results |= hugging_face(args.model, config, tokenizer, options, token_range)
        release_gpu_memory()
    if {"sweep", "mixed", "prefix-cache"} & set(args.parts):
        make_engine = engine_maker(config, load_model(config))
        if "sweep" in args.parts:
            cuda = config.device == "cuda"
            results |= sweep(make_engine, tokenizer, options, token_range, cuda)
        if "mixed" in args.parts:
            results |= mixed_prompts(make_engine, tokenizer, options, token_range)
        if "prefix-cache" in args.parts:
            results |= prefix_cache(make_engine, tokenizer, options, token_range)

    text = report(results)
    print(text)
    name = "engine" if set(args.parts) == set(PARTS) else "engine-" + "-".join(args.parts)
    print(f"Saved {write_results(results, name, text, RESULTS_DIR)}")


if __name__ == "__main__":
    main()
