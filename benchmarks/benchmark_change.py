"""Compare the engine before and after a change, on one machine (M11b, D-056).

The two folders each hold an installed `crowdserve` package:

pip install --no-deps --target <folder> <checkout>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from benchmark_engine import (
    DEFAULTS,
    RESULTS_DIR,
    Options,
    add_common_arguments,
    cell,
    config_from,
    engine_maker,
    environment,
    heading,
    summarize,
    sweep_points,
    table,
    write_results,
)

import crowdserve
import crowdserve.kernels.paged_attention as kernels
from crowdserve.model.loader import load_model

ORDER = ("before", "after", "after", "before")
DECIDING_CONCURRENCY = 32
LIMIT = 0.05
METRICS = {
    "tpot_p50_seconds": "TPOT p50",
    "ttft_p50_seconds": "TTFT p50",
    "output_tokens_per_second": "Output tokens/s",
}


def check_version(folder: Path) -> None:
    package = Path(crowdserve.__file__).resolve()
    if not package.is_relative_to(folder.resolve()):
        raise RuntimeError(
            f"this would measure {package} instead of the version in {folder}; "
            "an editable install of crowdserve hides other versions: uninstall it first"
        )


def measure_version(args: argparse.Namespace, options: Options) -> list[dict]:
    from crowdserve.tokenizer import Tokenizer

    config = config_from(args)
    if config.device == "cuda" and not kernels.triton_available():
        raise RuntimeError("the comparison uses the Triton kernel: install Triton")
    tokenizer = Tokenizer(args.model)
    token_range = (1000, tokenizer.tokenizer.vocab_size)
    kernel = "triton" if config.device == "cuda" else "reference"
    make_engine = engine_maker(config, load_model(config))
    return sweep_points(make_engine, tokenizer, options, token_range, kernel)


def run_version(folder: Path, arguments: list[str]) -> list[dict]:
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "points.json"
        command = [sys.executable, __file__, *arguments, "--version", str(folder)]
        command += ["--measure", str(output)]
        environ = os.environ | {"PYTHONPATH": str(folder)}
        subprocess.run(command, env=environ, check=True)
        return json.loads(output.read_text(encoding="utf-8"))


def combine(rounds: list[list[dict]]) -> list[dict]:
    points = []
    for same_point in zip(*rounds, strict=True):
        runs = [run for point in same_point for run in point["runs"]]
        points.append(same_point[0] | {"runs": runs, "summary": summarize(runs)})
    return points


def relative_changes(before: list[dict], after: list[dict]) -> list[dict]:
    changes = []
    for old, new in zip(before, after, strict=True):
        change = {"concurrency": old["concurrency"]}
        for metric in METRICS:
            old_value = old["summary"][metric]["median"]
            change[metric] = new["summary"][metric]["median"] / old_value - 1
        changes.append(change)
    return changes


def verdict(changes: list[dict]) -> dict:
    deciding = next(c for c in changes if c["concurrency"] == DECIDING_CONCURRENCY)
    worse = []
    for change in changes:
        for metric, name in METRICS.items():
            value = change[metric]
            loss = -value if metric == "output_tokens_per_second" else value
            if loss > LIMIT:
                worse.append(f"{name} at {change['concurrency']} clients ({value:+.1%})")
    faster = deciding["tpot_p50_seconds"] <= -LIMIT
    return {"faster": faster, "worse": worse, "keep": faster and not worse}


def report(results: dict) -> str:
    options, changes = results["options"], results["changes"]
    lines = heading("Before and after a change", results["environment"], options)
    lines += [
        f"Before: `{results['before_commit']}`. After: `{results['environment']['commit']}`.",
        "",
        (
            f"Order: {', '.join(ORDER)}, all on one machine, each in a new process with its own "
            "warm-ups. The runs of the two rounds of a version are combined."
        ),
        "",
        (
            f"{options['prompt_tokens']} prompt tokens, {options['output_tokens']} output tokens, "
            f"{options['requests_per_client']} requests per client, one after another."
        ),
        "",
    ]
    scales = {"tpot_p50_seconds": (1000, 2), "ttft_p50_seconds": (1000, 2)}
    for metric, name in METRICS.items():
        scale, digits = scales.get(metric, (1, 1))
        rows = [
            [
                change["concurrency"],
                cell(old["summary"], metric, scale, digits),
                cell(new["summary"], metric, scale, digits),
                f"{change[metric]:+.1%}",
            ]
            for old, new, change in zip(results["before"], results["after"], changes, strict=True)
        ]
        title = name if metric not in scales else f"{name} (ms)"
        lines += [f"## {title}", "", *table(["Clients", "Before", "After", "Change"], rows, 0)]

    decision = results["verdict"]
    worse = "; ".join(decision["worse"]) or "none"
    lines += [
        "## Rule (D-053)",
        "",
        (
            f"- TPOT at {DECIDING_CONCURRENCY} clients at least {LIMIT:.0%} lower: "
            f"{'yes' if decision['faster'] else 'no'}."
        ),
        f"- More than {LIMIT:.0%} worse: {worse}.",
        f"- Keep the change: **{'yes' if decision['keep'] else 'no'}**.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.set_defaults(warmup_runs=1, runs=3)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--before-commit", default="unknown")
    parser.add_argument("--version", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--measure", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    options = replace(DEFAULTS, warmup_runs=args.warmup_runs, runs=args.runs, seed=args.seed)

    if args.measure:
        check_version(args.version)
        args.measure.write_text(json.dumps(measure_version(args, options)), encoding="utf-8")
        return
    if not (args.before and args.after):
        parser.error("--before and --after are required")

    folders = {"before": args.before, "after": args.after}
    rounds: dict[str, list[list[dict]]] = {"before": [], "after": []}
    for version in ORDER:
        print(f"{version}, round {len(rounds[version]) + 1}", flush=True)
        seed = args.seed + 100 * len(rounds[version])
        arguments = [
            *("--model", args.model, "--device", args.device, "--seed", str(seed)),
            *("--warmup-runs", str(args.warmup_runs), "--runs", str(args.runs)),
            *("--gpu-memory-fraction", str(args.gpu_memory_fraction)),
        ]
        if args.num_blocks:
            arguments += ["--num-blocks", str(args.num_blocks)]
        rounds[version].append(run_version(folders[version], arguments))

    before, after = (combine(rounds[version]) for version in ("before", "after"))
    changes = relative_changes(before, after)
    results = {
        "environment": environment(config_from(args)),
        "before_commit": args.before_commit,
        "options": asdict(options),
        "order": ORDER,
        "before": before,
        "after": after,
        "changes": changes,
        "verdict": verdict(changes),
    }
    text = report(results)
    print(text)
    print(f"Saved {write_results(results, 'change', text, RESULTS_DIR)}")


if __name__ == "__main__":
    main()
