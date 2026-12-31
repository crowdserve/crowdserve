"""Draws the README charts from the result files of the full suite (M11c, D-053, D-076)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

NAMES = {
    "crowdserve": "CrowdServe",
    "vllm": "vLLM",
    "sglang": "SGLang",
    "hugging-face": "Hugging Face",
}
ENGINES = ("crowdserve", "vllm", "sglang")
COLORS = {
    "crowdserve": "#257de0",
    "vllm": "#f47230",
    "sglang": "#00b894",
    "hugging-face": "#8a8a8a",
}
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e6e6e6"
STARTS = {
    "startup_deleted": "First start, nothing compiled yet",
    "startup_kept": "Later starts, compiled files kept",
}
CROWD_LINES = {
    "default": ("CrowdServe, default", "crowdserve", (0, (5, 3))),
    "sglang": ("SGLang", "sglang", "solid"),
    "vllm": ("vLLM", "vllm", "solid"),
    "sharing": ("CrowdServe, shared replies", "crowdserve", "solid"),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "svg.hashsalt": "crowdserve",
    "text.color": INK,
    "axes.labelcolor": SECONDARY_INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
}


def load(files: list[Path]) -> dict:
    """Every part once; two files with the same part or a failed run are an error."""
    results: dict = {}
    for file in files:
        content = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(content, list):
            content = {"errors": [], "suite": content}
        if content["errors"]:
            raise ValueError(f"{file} has results of a run with errors")
        for part in ("suite", *STARTS):
            if part in content:
                if part in results:
                    raise ValueError(f"{part} is in more than one file")
                results[part] = content[part]
    missing = {"suite", *STARTS} - set(results)
    if missing:
        raise ValueError(f"no results for {', '.join(sorted(missing))}")
    if any(result["quick"] or not result["complete"] for result in results["suite"]):
        raise ValueError("the suite was a quick run, or has unfinished steps")
    return results


def points(suite: list[dict], part: str, name: str) -> list[dict]:
    return [
        point
        for result in suite
        if (result["part"], result["name"]) == (part, name)
        for point in result["points"]
    ]


def medians(pairs: list[tuple[int, float]]) -> dict[int, float]:
    """The median over the repeats, by number of clients or questions."""
    return {
        key: statistics.median(value for other, value in pairs if other == key)
        for key in sorted({key for key, _ in pairs})
    }


def speeds(suite: list[dict]) -> dict[str, dict[int, float]]:
    """Output tokens per second with different prompts of 512 tokens, by engine and clients."""
    return {
        engine: medians(
            [
                (point["clients"], point["output_tokens_per_second"])
                for point in points(suite, "load", engine)
                if (point["prompt_tokens"], point["shared_tokens"]) == (512, 0)
            ]
        )
        for engine in NAMES
    }


def crowd_seconds(suite: list[dict]) -> dict[str, dict[int, float]]:
    """Seconds until the whole crowd has its replies, by line and number of questions.

    Until D-076 sharing was on by default, and the run without it had a name of its own.
    """
    before = any(result["name"] == "crowdserve-no-sharing" for result in suite)
    own = (
        ("crowdserve-no-sharing", "crowdserve") if before else ("crowdserve", "crowdserve-sharing")
    )
    names = {"default": own[0], "sglang": "sglang", "vllm": "vllm", "sharing": own[1]}
    return {
        line: medians(
            [
                (point["questions"], statistics.median(run["seconds"] for run in point["runs"]))
                for point in points(suite, "crowd", name)
                if point["spread_seconds"] == 0
            ]
        )
        for line, name in names.items()
    }


def start_seconds(results: dict, part: str) -> dict[str, float]:
    """Startup time with the default settings, by engine."""
    found = {
        entry["engine"]: entry["summary"]["seconds"]["median"]
        for entry in results[part]
        if entry["settings"] == "default"
    }
    return {engine: found[engine] for engine in ENGINES}


def clean(axes) -> None:
    axes.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axes.tick_params(length=0)


def title(figure, text: str, details: str) -> None:
    figure.text(0.015, 0.97, text, fontsize=13, fontweight="bold", va="top")
    figure.text(0.015, 0.895, details, fontsize=9.5, color=SECONDARY_INK, va="top")


def draw_lines(plt, lines: list[tuple], names_at: int, digits: int):
    """Lines over evenly spaced numbers. Each has its name and value at its first or last point."""
    figure, axes = plt.subplots(figsize=(8, 4.2))
    figure.subplots_adjust(top=0.8, bottom=0.14)
    counts = max((values for *_, values in lines), key=len)
    places = {count: place for place, count in enumerate(counts)}
    for name, color, style, values in lines:
        at = [places[count] for count in values]
        heights = list(values.values())
        axes.plot(
            at,
            heights,
            color=color,
            linewidth=2,
            linestyle=style,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            solid_capstyle="round",
            clip_on=False,
        )
        axes.annotate(
            f"{name}  {heights[names_at]:,.{digits}f}",
            (at[names_at], heights[names_at]),
            xytext=(-10 if names_at == 0 else 10, 0),
            textcoords="offset points",
            ha="right" if names_at == 0 else "left",
            va="center",
            fontsize=9.5,
        )
    axes.set_xticks(range(len(places)), [str(count) for count in places])
    axes.set_xlim(-0.05, len(places) - 0.95)
    axes.set_ylim(bottom=0)
    axes.yaxis.set_major_formatter("{x:,.0f}")
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(pad=9)
    clean(axes)
    return figure, axes


def draw_speed(plt, values: dict[str, dict[int, float]]):
    lines = [(NAMES[name], COLORS[name], "solid", found) for name, found in values.items()]
    figure, axes = draw_lines(plt, lines, -1, 0)
    figure.subplots_adjust(left=0.085, right=0.8)
    axes.set_xlabel("Clients at the same time")
    title(
        figure,
        "Output tokens per second",
        "Higher is better. 512 prompt tokens and 128 output tokens per request, all prompts "
        "different.",
    )
    return figure


def draw_crowd(plt, values: dict[str, dict[int, float]]):
    lines = [
        (name, COLORS[engine], style, values[line])
        for line, (name, engine, style) in CROWD_LINES.items()
    ]
    figure, axes = draw_lines(plt, lines, 0, 1)
    figure.subplots_adjust(left=0.29, right=0.96)
    axes.set_xlabel("Number of different questions among the 256 clients")
    axes.yaxis.set_tick_params(labelleft=False, labelright=True)
    title(
        figure,
        "Seconds until 256 clients have their complete replies",
        "Lower is better. All ask at the same moment, 512 prompt tokens and 128 output tokens each.",
    )
    return figure


def draw_startup(plt, values: dict[str, dict[str, float]]):
    figure, panels = plt.subplots(len(values), 1, figsize=(8, 4.0), sharex=True)
    figure.subplots_adjust(left=0.115, right=0.93, top=0.76, bottom=0.03, hspace=0.45)
    for axes, (part, seconds) in zip(panels, values.items(), strict=True):
        engines = list(seconds)
        bars = axes.barh(
            [NAMES[engine] for engine in engines],
            list(seconds.values()),
            0.55,
            color=[COLORS[engine] for engine in engines],
        )
        axes.bar_label(bars, fmt="{:,.1f} s", padding=4, fontsize=9.5, color=INK)
        axes.invert_yaxis()
        axes.set_title(STARTS[part], loc="left", x=0, fontsize=10, color=INK)
        axes.tick_params(axis="y", labelcolor=INK)
        axes.xaxis.set_visible(False)
        clean(axes)
    title(
        figure,
        "Seconds from starting the server to the first token",
        "Lower is better. Default settings of each engine.",
    )
    return figure


def draw(results: dict, directory: Path) -> list[Path]:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with mpl.rc_context(STYLE):
        figures = {
            "speed": draw_speed(plt, speeds(results["suite"])),
            "crowd": draw_crowd(plt, crowd_seconds(results["suite"])),
            "startup": draw_startup(plt, {part: start_seconds(results, part) for part in STARTS}),
        }
        for name, figure in figures.items():
            paths.append(directory / f"{name}.svg")
            figure.savefig(paths[-1], metadata={"Date": None})
            plt.close(figure)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "files", nargs="+", type=Path, help="JSON files of the suite and both startups"
    )
    parser.add_argument("--output", type=Path, default=Path("docs/images"))
    args = parser.parse_args(argv)
    for path in draw(load(args.files), args.output):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
