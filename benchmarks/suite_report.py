"""The report of the full benchmark suite, from whatever steps finished.

python benchmarks/suite_report.py gpu-run-logs/20270101-220000-abc1234
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable
from pathlib import Path

from suite import is_step_finished, read_json, read_usage, spent_dollars
from suite_plan import DOLLARS_PER_HOUR, Job, plan

NAMES = {
    "crowdserve": "CrowdServe",
    "crowdserve-256": "CrowdServe, 256 requests at once",
    "crowdserve-sharing": "CrowdServe with shared replies",
    "crowdserve-no-graphs": "CrowdServe without CUDA Graphs",
    "crowdserve-no-prefix-cache": "CrowdServe without prefix caching",
    "crowdserve-reply-cache": "CrowdServe with reply caching",
    "vllm": "vLLM",
    "vllm-64": "vLLM, 64 requests at once",
    "sglang": "SGLang",
    "sglang-64": "SGLang, 64 requests at once",
    "hugging-face": "Hugging Face `generate()`",
}
QUALITY_MARGIN = 0.03
QUALITY_LEAST_CORRECT = 0.2
SHARING_MARGIN = 0.02
MERGING_MARGIN = 0.10
ATTAINMENTS = (0.90, 0.99)
MISSING = "not measured"

Results = dict[tuple[str, str], list[dict]]


def read_results(folder: Path) -> Results:
    """The results of each step by repeat. A partial result counts only without a complete one."""
    results: Results = {}
    for path in sorted(folder.glob("*.json")):
        result = read_json(path)
        if not result or "part" not in result:
            continue
        complete = path.with_name(path.name.replace(".partial.json", ".json"))
        if path.name.endswith(".partial.json") and (read_json(complete) or {}).get("complete"):
            continue
        results.setdefault((result["part"], result["name"]), []).append(result)
    return results


def cell(values: list[float | None], scale: float = 1, digits: int = 0) -> str:
    """The median over the repeats, with the lowest and highest one in brackets."""
    found = [value * scale for value in values if value is not None]
    if not found:
        return MISSING
    median = f"{statistics.median(found):,.{digits}f}"
    if len(found) == 1:
        return median
    return f"{median} ({min(found):,.{digits}f} to {max(found):,.{digits}f})"


def table(columns: list[str], rows: list[list[str]], text_columns: int = 1) -> list[str]:
    align = ["---"] * text_columns + ["---:"] * (len(columns) - text_columns)
    return ["| " + " | ".join(line) + " |" for line in (columns, align, *rows)] + [""]


def get(item: dict, key: str) -> float | None:
    """`key` is a name, or a name and a statistic such as `gap_seconds.p99`."""
    name, _, statistic = key.partition(".")
    value = item.get(name)
    return value.get(statistic) if statistic and value else None if statistic else value


def matching(results: Results, part: str, name: str, **wanted: float) -> list[dict]:
    """The measurements of one point, one for each repeat."""
    return [
        point
        for result in results.get((part, name), [])
        for point in result.get("points", [])
        if all(point.get(key) == value for key, value in wanted.items())
    ]


def workloads(results: Results, part: str) -> list[dict]:
    keys = ("clients", "prompt_tokens", "shared_tokens")
    found: dict[tuple, dict] = {}
    for (name, _), repeats in results.items():
        for result in repeats if name == part else []:
            for point in result["points"]:
                found.setdefault(
                    tuple(point[key] for key in keys), {key: point[key] for key in keys}
                )
    order = sorted(found, key=lambda values: (values[2], values[1] != 512, values[1], values[0]))
    return [found[values] for values in order]


def describe(workload: dict) -> str:
    clients = f"{workload['clients']} client" + ("s" if workload["clients"] > 1 else "")
    if workload["shared_tokens"]:
        own, shared = workload["prompt_tokens"], workload["shared_tokens"]
        return f"{clients}, {shared:,} shared and {own} own tokens"
    return f"{clients}, {workload['prompt_tokens']:,} tokens"


def names_in(results: Results, part: str) -> list[str]:
    return [name for name in NAMES if (part, name) in results]


def metric_rows(
    results: Results, part: str, metrics: list[tuple[str, float, int]]
) -> list[list[str]]:
    rows = []
    for workload in workloads(results, part):
        for name in names_in(results, part):
            found = matching(results, part, name, **workload)
            if found:
                cells = [
                    cell([get(point, key) for point in found], scale, digits)
                    for key, scale, digits in metrics
                ]
                rows.append([describe(workload), NAMES[name], *cells])
    return rows


SPEED = {
    "Tokens/s": ("output_tokens_per_second", 1, 0),
    "Requests/s": ("requests_per_second", 1, 2),
}
FIRST_TOKEN = {
    f"First token {name} (ms)": (f"first_token_seconds.{name}", 1000, 0)
    for name in ("mean", "p50", "p90", "p95", "p99")
}
PER_TOKEN = {
    f"Per token {name} (ms)": (f"seconds_per_token.{name}", 1000, 1)
    for name in ("mean", "p50", "p99")
}
GAPS = {
    f"Gap {name} (ms)": (f"gap_seconds.{name}", 1000, 1) for name in ("p50", "p95", "p99", "max")
}
REPLIES = {
    f"Whole reply {name} (s)": (f"reply_seconds.{name}", 1, 2) for name in ("mean", "p50", "p99")
}


def metric_table(results: Results, part: str, metrics: dict) -> list[str]:
    rows = metric_rows(results, part, list(metrics.values()))
    return table(["Workload", "Engine", *metrics], rows, 2)


def load_section(results: Results) -> list[str]:
    return [
        "## Load: a fixed number of clients",
        "",
        (
            "Every client waits for its reply before it sends its next request. All prompts are "
            "different and every reply has 128 tokens. The first request of every client does not "
            "count for the times. Hugging Face gets all requests as one batch, and its first token "
            "is timed separately."
        ),
        "",
        *metric_table(results, "load", SPEED | FIRST_TOKEN),
        *metric_table(results, "load", PER_TOKEN | GAPS | REPLIES),
    ]


def highest_rate(result: dict, limits: str, attainment: float) -> float:
    """The highest rate such that it and all lower rates keep enough requests in the limits."""
    best = 0.0
    for point in result["points"]:
        if point["share_within_limits"][limits] < attainment:
            break
        best = point["rate"]
    return best


def traffic_section(results: Results) -> list[str]:
    names = names_in(results, "traffic")
    rates = sorted(
        {
            point["rate"]
            for name in names
            for result in results["traffic", name]
            for point in result["points"]
        }
    )
    rows = []
    for rate in rates:
        for name in names:
            found = matching(results, "traffic", name, rate=rate)
            if found:
                shares = [
                    cell([point["share_within_limits"][limits] for point in found], 100)
                    for limits in ("interactive", "relaxed")
                ]
                times = [
                    cell([get(point, key) for point in found], 1000, digits)
                    for key, digits in (
                        ("first_token_seconds.p50", 0),
                        ("first_token_seconds.p99", 0),
                        ("seconds_per_token.p50", 1),
                        ("seconds_per_token.p99", 1),
                    )
                ]
                rows.append([f"{rate:g}", NAMES[name], *shares, *times])
    best = [
        [
            NAMES[name],
            *(
                cell([highest_rate(item, limits, share) for item in results["traffic", name]])
                for limits in ("interactive", "relaxed")
                for share in ATTAINMENTS
            ),
        ]
        for name in names
    ]
    columns = [
        f"{share:.0%} within {limits}"
        for limits in ("interactive", "relaxed")
        for share in ATTAINMENTS
    ]
    times = ["First token p50 (ms)", "p99", "Per token p50 (ms)", "p99"]
    return [
        "## Traffic: requests that arrive at random moments",
        "",
        (
            "Prompt and reply lengths come from a real chat service (Azure, 2023), arrivals are a "
            "Poisson process, and the texts are random. The limits are those of MLPerf for a small "
            "model: interactive is a first token within 0.5 s and 30 ms per token, relaxed 2 s and "
            "100 ms. A rate is left out for an engine after a rate at which fewer than half of its "
            "requests were within the relaxed limits."
        ),
        "",
        "The highest number of requests per second at which enough requests are within the limits:",
        "",
        *table(["Engine", *columns], best),
        *table(
            ["Requests/s", "Engine", "Within interactive (%)", "Within relaxed (%)", *times],
            rows,
            2,
        ),
    ]


def crowd_values(results: Results, name: str, key: str, **wanted: float) -> list[float]:
    """The median over the runs of each repeat."""
    return [
        statistics.median([get(run, key) or math.inf for run in point["runs"]])
        for point in matching(results, "crowd", name, **wanted)
    ]


def crowd_kinds(results: Results) -> list[tuple[int, float]]:
    kinds = {
        (point["questions"], point["spread_seconds"])
        for (part, _), repeats in results.items()
        for result in (repeats if part == "crowd" else [])
        for point in result["points"]
    }
    return sorted(kinds, key=lambda kind: (kind[1], kind[0]))


def crowd_section(results: Results) -> list[str]:
    names = names_in(results, "crowd")
    lines = [
        "## Crowd: 256 clients at the same moment",
        "",
        "Prompts of 512 tokens, replies of 128 tokens.",
        "",
    ]
    for title, key, scale, digits in (
        ("Seconds until all replies are complete", "seconds", 1, 2),
        ("First token p50 (ms)", "first_token_seconds.p50", 1000, 0),
        ("First token p99 (ms)", "first_token_seconds.p99", 1000, 0),
    ):
        rows = []
        for questions, seconds in crowd_kinds(results):
            label = f"{questions}" + (f", within {seconds:g} s" if seconds else "")
            wanted = {"questions": questions, "spread_seconds": seconds}
            rows.append(
                [
                    label,
                    *(cell(crowd_values(results, n, key, **wanted), scale, digits) for n in names),
                ]
            )
        lines += [f"{title}:", ""]
        lines += table(["Different questions", *(NAMES[name] for name in names)], rows)
    return lines


def merging_kinds(results: Results) -> list[dict]:
    """The crowds of the merging part, in the order in which they ran."""
    keys = ("questions", "spread_seconds", "own_limits")
    found = []
    for (part, _), repeats in results.items():
        for result in repeats if part == "merging" else []:
            for point in result["points"]:
                kind = {key: point[key] for key in keys}
                if kind not in found:
                    found.append(kind)
    return found


def merging_values(results: Results, name: str, way: str, key: str, kind: dict) -> list[float]:
    """The median over the runs of each repeat."""
    return [
        statistics.median([get(run, key) or math.inf for run in point["runs"]])
        for point in matching(results, "merging", name, way=way, **kind)
    ]


def describe_crowd(kind: dict) -> str:
    text = f"{kind['questions']}" + (", own limits" if kind["own_limits"] else "")
    return text + (f", within {kind['spread_seconds']:g} s" if kind["spread_seconds"] else "")


def merging_section(results: Results) -> list[str]:
    ways = [
        (name, way)
        for name in names_in(results, "merging")
        for way in ("direct", "proxy")
        if any(matching(results, "merging", name, way=way))
    ]
    lines = [
        "## Merging: shared replies against a proxy in front of the engine",
        "",
        (
            "256 clients with prompts of 512 tokens. Replies have 128 tokens, or with own limits a "
            "different number for each client, from 64 to 191. The proxy sends equal requests to the "
            "engine once and copies the reply to everybody who asked."
        ),
        "",
    ]
    for title, key, scale, digits in (
        ("Seconds until all replies are complete", "seconds", 1, 2),
        ("First token p50 (ms)", "first_token_seconds.p50", 1000, 0),
        ("First token p99 (ms)", "first_token_seconds.p99", 1000, 0),
    ):
        rows = [
            [
                describe_crowd(kind),
                *(
                    cell(merging_values(results, name, way, key, kind), scale, digits)
                    for name, way in ways
                ),
            ]
            for kind in merging_kinds(results)
        ]
        names = [
            NAMES[name] + (" behind the proxy" if way == "proxy" else "") for name, way in ways
        ]
        lines += [f"{title}:", "", *table(["Different questions", *names], rows)]
    alone = {
        way: [
            result[f"clients_alone_{way}_seconds"]
            for (part, _), repeats in results.items()
            for result in (repeats if part == "merging" else [])
            if f"clients_alone_{way}_seconds" in result
        ]
        for way in ("direct", "proxy")
    }
    return [
        *lines,
        (
            "With a stand-in server that computes nothing, the clients need "
            f"{cell(alone['direct'], 1, 2)} s, and {cell(alone['proxy'], 1, 2)} s through the proxy."
        ),
        "",
    ]


def compare_seconds(ours: list[float], others: list[float]) -> str:
    """Faster or slower only if the medians differ enough and no repeat contradicts them."""
    for word, one, other in (("faster", ours, others), ("slower", others, ours)):
        enough = statistics.median(one) <= (1 - MERGING_MARGIN) * statistics.median(other)
        if enough and max(one) < min(other):
            return word
    return "level"


def merging_verdicts(results: Results) -> list[str]:
    lines = []
    for name in ("crowdserve", "vllm", "sglang"):
        found: dict[str, list[str]] = {"faster": [], "level": [], "slower": []}
        for kind in merging_kinds(results):
            ours = merging_values(results, "crowdserve-sharing", "direct", "seconds", kind)
            others = merging_values(results, name, "proxy", "seconds", kind)
            if ours and others:
                found[compare_seconds(ours, others)].append(describe_crowd(kind))
        if any(found.values()):
            words = "; ".join(
                f"{word}: {' / '.join(kinds)}" for word, kinds in found.items() if kinds
            )
            lines.append(
                f"- **Merging:** CrowdServe with shared replies against {NAMES[name]} behind the "
                f"proxy, by number of different questions. {words}. (The rule: at least "
                f"{MERGING_MARGIN:.0%} between the medians, and no overlap of the repeats.)"
            )
    return lines


def paired_changes(results: Results, name: str, key: str, workload: dict) -> list[float]:
    """The change against the default settings, for each repeat on the same machine."""
    changes = []
    for result in results.get(("switches", name), []):
        for base in results.get(("switches", "crowdserve"), []):
            if base["repeat"] == result["repeat"]:
                pair = [
                    get(point, key)
                    for item in (base, result)
                    for point in matching(
                        {("switches", name): [item]}, "switches", name, **workload
                    )
                ]
                if len(pair) == 2 and None not in pair:
                    changes.append(pair[1] / pair[0] - 1)
    return changes


def switches_section(results: Results) -> list[str]:
    metrics = {
        "Tokens/s": "output_tokens_per_second",
        "First token p50": "first_token_seconds.p50",
        "Per token p50": "seconds_per_token.p50",
    }
    rows = []
    for workload in workloads(results, "switches"):
        for name in names_in(results, "switches"):
            if name != "crowdserve":
                changes = [
                    cell(paired_changes(results, name, key, workload), 100, 1)
                    for key in metrics.values()
                ]
                rows.append([describe(workload), NAMES[name], *changes])
    return [
        "## Switches: what each part of CrowdServe brings",
        "",
        "Change in percent against the default settings, in the same job.",
        "",
        *table(["Workload", "Setting", *metrics], rows, 2),
        *metric_table(results, "switches", SPEED | FIRST_TOKEN | PER_TOKEN),
    ]


def equal_limits_section(results: Results) -> list[str]:
    metrics = SPEED | FIRST_TOKEN | PER_TOKEN
    return [
        "## Equal limits: the same number of requests at once",
        "",
        (
            "By default CrowdServe computes at most 64 requests at once and vLLM 256 on this GPU. The "
            "results with the default settings are in the load section."
        ),
        "",
        *metric_table(results, "equal-limits", metrics),
    ]


def wilson(correct: int, count: int) -> tuple[float, float]:
    z, share = 1.96, correct / count
    middle = (share + z * z / (2 * count)) / (1 + z * z / count)
    half = z / (1 + z * z / count) * math.sqrt(share * (1 - share) / count + (z / count / 2) ** 2)
    return middle - half, middle + half


def compare_answers(ours: list[bool | None], theirs: list[bool | None]) -> dict[str, float]:
    """The same questions answered twice: the difference with its 95% interval, and McNemar's
    exact test."""
    pairs = [pair for pair in zip(ours, theirs, strict=True) if None not in pair]
    only_ours = sum(one and not other for one, other in pairs)
    only_theirs = sum(other and not one for one, other in pairs)
    count, different = len(pairs), only_ours + only_theirs
    difference = (only_ours - only_theirs) / count
    error = math.sqrt(max(0.0, different / count - difference**2) / count)
    tail = sum(math.comb(different, k) for k in range(min(only_ours, only_theirs) + 1))
    return {
        "questions": count,
        "only_ours": only_ours,
        "only_theirs": only_theirs,
        "difference": difference,
        "low": difference - 1.96 * error,
        "high": difference + 1.96 * error,
        "p": min(1.0, 2 * tail / 2**different),
    }


def quality_section(results: Results) -> list[str]:
    rows = []
    reference = (results.get(("quality", "hugging-face")) or [None])[0]
    for name in names_in(results, "quality"):
        (result, *_) = results["quality", name]
        if "correct" not in result:
            continue
        answered = [value for value in result["correct"] if value is not None]
        low, high = wilson(sum(answered), len(answered))
        row = [NAMES[name], f"{sum(answered)} of {len(answered)}"]
        row.append(f"{sum(answered) / len(answered):.1%} ({low:.1%} to {high:.1%})")
        if reference and name != "hugging-face":
            found = compare_answers(result["correct"], reference["correct"])
            same = [
                one == other
                for one, other in zip(result["texts"], reference["texts"], strict=True)
                if None not in (one, other)
            ]
            row += [
                (
                    f"{found['difference'] * 100:+.1f} "
                    f"({found['low'] * 100:+.1f} to {found['high'] * 100:+.1f})"
                ),
                f"{found['only_ours']} and {found['only_theirs']}",
                f"{found['p']:.2f}",
                f"{sum(same) / len(same):.0%}",
            ]
        else:
            row += ["", "", "", ""]
        rows.append(row)
    columns = ["Engine", "Correct", "Share (95% interval)", "Points against Hugging Face"]
    columns += ["Only it / only Hugging Face correct", "p (McNemar)", "Same text"]
    return [
        "## Quality: grade school math (GSM8K)",
        "",
        (
            "All test questions, greedy, at most 512 tokens per reply, no examples in the prompt. "
            "The answer is the last number in the last box, or else in the reply."
        ),
        "",
        *table(columns, rows),
    ]


def resources_section(results: Results) -> list[str]:
    rows = []
    for name in names_in(results, "load"):
        repeats = results["load", name]
        busy = matching(results, "load", name, clients=64, prompt_tokens=512, shared_tokens=0)
        energy = [
            point["watts"] * point["seconds"] / point["output_tokens"] * 1000
            for point in busy
            if point.get("watts")
        ]
        price = [
            DOLLARS_PER_HOUR / 3600 / point["output_tokens_per_second"] * 1e6 for point in busy
        ]
        rows.append(
            [
                NAMES[name],
                cell([result.get("start_seconds") for result in repeats], 1, 1),
                cell([result.get("kv_cache_tokens") for result in repeats]),
                cell([point.get("gpu_memory_mib") for point in busy]),
                cell([point.get("watts") for point in busy]),
                cell(energy),
                cell(price, 1, 3),
            ]
        )
    columns = ["Engine", "Start to first token (s)", "KV cache (tokens)", "GPU memory (MiB)"]
    columns += ["Power (W)", "Joules per 1,000 tokens", "$ per million output tokens"]
    return [
        "## Resources, with 64 clients",
        "",
        (
            "The start depends on what the machine has in its caches; the startup reports control "
            f"that. The price is that of the whole container, ${DOLLARS_PER_HOUR} per hour."
        ),
        "",
        *table(columns, rows),
    ]


def soak_section(results: Results) -> list[str]:
    ((result, *_),) = [results["soak", "crowdserve"]]
    if "stats_after" not in result:
        return ["## Soak", "", MISSING, ""]
    stats = result["stats_after"]
    parts = [result.get("first_third") or {}, result.get("last_third") or {}]
    first, last = (get(part, "first_token_seconds.p99") for part in parts)
    rows = [
        ["Requests", f"{result['requests']:,}"],
        ["Clients that left early", f"{result['leaving_clients']:,}"],
        ["Failed requests", str(result["failed_requests"])],
        ["Unfinished requests afterwards", str(stats["num_running"] + stats["num_waiting"])],
        ["Blocks still in use afterwards", str(stats["active_blocks"])],
        ["First token p99, first third (ms)", cell([first], 1000)],
        ["First token p99, last third (ms)", cell([last], 1000)],
        ["Memory of the server before (MiB)", cell([result["memory_mib_before"]])],
        ["Memory of the server after (MiB)", cell([result["memory_mib_after"]])],
    ]
    return ["## Soak: a long run with clients that leave", "", *table(["", "CrowdServe"], rows)]


def scripts_section(results: Results) -> list[str]:
    rows = [
        [f"{part}, {name}", "<br>".join(line.replace("|", "/") for line in result["last_lines"])]
        for (part, name), repeats in results.items()
        for result in repeats
        if "last_lines" in result
    ]
    files = sorted(
        {
            file
            for repeats in results.values()
            for item in repeats
            for file in item.get("reports", [])
        }
    )
    lines = ["## Tests and other scripts", "", *table(["Step", "Last lines"], rows, 2)]
    return [*lines, *(f"- `{file}`" for file in files if file.endswith(".md")), ""]


def verdicts(results: Results) -> list[str]:
    """The rules for our claims, which were fixed before the first run."""
    lines = []
    reference = (results.get(("quality", "hugging-face")) or [{}])[0].get("correct")
    ours = (results.get(("quality", "crowdserve")) or [{}])[0].get("correct")
    if reference and ours and sum(filter(None, reference)) < QUALITY_LEAST_CORRECT * len(reference):
        lines.append("- **Quality:** no verdict, Hugging Face itself is right too rarely.")
    elif reference and ours:
        found = compare_answers(ours, reference)
        good = -QUALITY_MARGIN < found["low"] and found["high"] < QUALITY_MARGIN
        lines.append(
            f"- **Quality:** CrowdServe is {'as good as' if good else 'NOT shown to be as good as'} "
            f"Hugging Face: the 95% interval of the difference is {found['low'] * 100:+.1f} to "
            f"{found['high'] * 100:+.1f} points (the rule: within 3 points)."
        )
    workload = {"clients": 32, "prompt_tokens": 512, "shared_tokens": 0}
    changes = paired_changes(results, "crowdserve-sharing", "seconds_per_token.p50", workload)
    if changes:
        cost = statistics.median(changes)
        good = cost <= SHARING_MARGIN
        lines.append(
            f"- **Shared replies {'may' if good else 'may NOT'} be on by default:** with only "
            f"different prompts they change the time per token by {cost * 100:+.1f}% (the rule: "
            "at most 2% slower)."
        )
    first = []
    for questions, seconds in crowd_kinds(results):
        medians = {
            name: statistics.median(values)
            for name in ("crowdserve-sharing", "vllm", "sglang")
            if (
                values := crowd_values(
                    results, name, "seconds", questions=questions, spread_seconds=seconds
                )
            )
        }
        if seconds == 0 and len(medians) == 3:
            first.append((questions, min(medians, key=medians.get) == "crowdserve-sharing"))
    if first:
        won, lost = (
            ", ".join(str(questions) for questions, best in first if best is wanted) or "no number"
            for wanted in (True, False)
        )
        lines.append(
            f"- **Crowd:** number of different questions with which CrowdServe with shared replies is "
            f"done first: {won}; with which another engine is: {lost}. Both belong in every claim."
        )
    lines += merging_verdicts(results)
    soaked = (results.get(("soak", "crowdserve")) or [{}])[0]
    if "stats_after" in soaked:
        stats = soaked["stats_after"]
        left = stats["num_running"] + stats["num_waiting"] + stats["active_blocks"]
        good = left == 0 and soaked["failed_requests"] == 0
        lines.append(
            f"- **Soak:** {'passed' if good else 'FAILED'} (the rule: no failed request, and no "
            "request or block left behind)."
        )
    return lines


def status_lines(folder: Path, jobs: list[Job], results: Results) -> list[str]:
    steps = [step for job in jobs for step in job.steps]
    missing = [step for step in steps if not is_step_finished(folder, step)]
    lines = [f"- Finished: {len(steps) - len(missing)} of {len(steps)} steps"]
    for step in missing:
        partial = (folder / f"{step.id}.partial.json").exists()
        lines.append(f"- NOT finished: `{step.id}`{', partial result used' if partial else ''}")
    failures = {
        f"{part}, {name}": sum(
            item.get("failed_requests", 0)
            for result in repeats
            for point in [result, *result.get("points", [])]
            for item in point.get("runs", [point])
        )
        for (part, name), repeats in results.items()
    }
    failed = ", ".join(f"{count} ({name})" for name, count in failures.items() if count)
    return [*lines, f"- Failed requests: {failed or 'none'}"]


SECTIONS: dict[str, Callable[[Results], list[str]]] = {
    "quality": quality_section,
    "load": load_section,
    "traffic": traffic_section,
    "crowd": crowd_section,
    "merging": merging_section,
    "equal-limits": equal_limits_section,
    "switches": switches_section,
    "soak": soak_section,
}


def report(folder: Path, jobs: list[Job]) -> str:
    results = read_results(folder)
    everything = [result for repeats in results.values() for result in repeats]
    environments = [result["environment"] for result in everything]

    def seen(key: str) -> str:
        return ", ".join(sorted({str(environment[key]) for environment in environments}))

    lines = ["# Full benchmark suite", ""]
    if any(result["quick"] for result in everything):
        lines += ["**A quick run: these numbers only show that everything works.**", ""]
    if environments:
        lines += [
            f"- Commit: `{seen('commit')}`",
            f"- Date: {seen('date')}",
            f"- GPU: {seen('gpu')}, driver {seen('driver')}",
            f"- CPU: {seen('cpu')}, {seen('cpu_count')} cores",
            f"- Machines: {len({result['machine'] for result in everything})}",
        ]
        for engine, found in environments[0]["versions"].items():
            text = ", ".join(f"{name} {version}" for name, version in found.items())
            lines.append(f"- {engine}: {text}")
    lost = sum(not machine.get("ended") for machine in read_usage(folder))
    lines += [f"- Estimated cost: ${spent_dollars(folder):.2f}"]
    lines += [f"- Machines that were taken away by Modal, or are still working: {lost}"]
    lines += status_lines(folder, jobs, results)
    lines += ["", "Values are the median over the repeats, with the lowest and highest one in"]
    lines += ["brackets. Every repeat starts new servers and uses new prompts.", ""]
    checked = verdicts(results)
    if checked:
        lines += ["## Rules that were fixed before the run", "", *checked, ""]
    for part, section in SECTIONS.items():
        if any(name == part for name, _ in results):
            lines += guarded(section, results)
        if part == "load" and any(name == part for name, _ in results):
            lines += guarded(resources_section, results)
    if any("last_lines" in result for result in everything):
        lines += guarded(scripts_section, results)
    return "\n".join(lines).rstrip() + "\n"


def guarded(section: Callable[[Results], list[str]], results: Results) -> list[str]:
    """One section that cannot be written must not cost the rest of the report."""
    try:
        return section(results)
    except Exception as error:  # noqa: BLE001
        return [f"## {section.__name__}", "", f"Could not be written: {error!r}", ""]


def without_texts(results: Results) -> list[dict]:
    return [
        {key: value for key, value in result.items() if key != "texts"}
        for repeats in results.values()
        for result in repeats
    ]


def write_report(folder: Path) -> tuple[Path, Path]:
    settings = read_json(folder / "run.json") or {}
    jobs = plan(settings.get("quick", False), settings.get("only", ()))
    text, data = folder / "report.md", folder / "report-data.json"
    text.write_text(report(folder, jobs), encoding="utf-8")
    data.write_text(json.dumps(without_texts(read_results(folder))) + "\n", encoding="utf-8")
    return text, data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    text, data = write_report(args.folder)
    print(text.read_text(encoding="utf-8"))
    print(f"Saved {text} and {data}")


if __name__ == "__main__":
    main()
