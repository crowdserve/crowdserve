"""Draws the README charts from the result files of `compare_engines.py` (M11c, D-053)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {"servellm": "ServeLLM", "vllm": "vLLM", "sglang": "SGLang"}
COLORS = {"servellm": "#257de0", "vllm": "#f47230", "sglang": "#00b894"}
INK, SECONDARY_INK = "#191919", "#666666"
STARTS = {
    "startup_deleted": "First start, nothing compiled yet",
    "startup_kept": "Later starts, compiled files kept",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "svg.hashsalt": "servellm",
    "text.color": INK,
    "axes.labelcolor": SECONDARY_INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
}


def load(files: list[Path]) -> dict:
    """Every part once; two files with the same part or a failed engine are an error."""
    results: dict = {}
    for file in files:
        content = json.loads(file.read_text(encoding="utf-8"))
        if content["errors"]:
            raise ValueError(f"{file} has results of a run with errors")
        for part in ("http", *STARTS):
            if part in content:
                if part in results:
                    raise ValueError(f"{part} is in more than one file")
                results[part] = content[part]
    missing = {"http", *STARTS} - set(results)
    if missing:
        raise ValueError(f"no results for {', '.join(sorted(missing))}")
    return results


def speeds(results: dict) -> dict[str, dict[int, float]]:
    """Output tokens per second of the sweep, by engine and number of clients."""
    found = {
        entry["engine"]: {
            point["clients"]: point["summary"]["output_tokens_per_second"]["median"]
            for point in entry["points"]
            if point["name"] == "sweep"
        }
        for entry in results["http"]
    }
    return {engine: found[engine] for engine in NAMES}


def start_seconds(results: dict, part: str) -> dict[str, float]:
    """Startup time with the default settings, by engine."""
    found = {
        entry["engine"]: entry["summary"]["seconds"]["median"]
        for entry in results[part]
        if entry["settings"] == "default"
    }
    return {engine: found[engine] for engine in NAMES}


def clean(axes) -> None:
    axes.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axes.tick_params(length=0)


def title(figure, text: str, details: str) -> None:
    figure.text(0.015, 0.97, text, fontsize=13, fontweight="bold", va="top")
    figure.text(0.015, 0.895, details, fontsize=9.5, color=SECONDARY_INK, va="top")


def draw_speed(plt, values: dict[str, dict[int, float]]):
    figure, axes = plt.subplots(figsize=(8, 4.2))
    figure.subplots_adjust(left=0.015, right=0.985, top=0.74, bottom=0.13)
    clients = list(values["servellm"])
    width = 0.2
    for number, (engine, by_clients) in enumerate(values.items()):
        places = [group + (number - 1) * (width + 0.025) for group in range(len(clients))]
        bars = axes.bar(
            places, by_clients.values(), width, color=COLORS[engine], label=NAMES[engine]
        )
        axes.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=8.5, color=INK)
    axes.set_xticks(range(len(clients)), [str(count) for count in clients])
    axes.set_xlabel("Clients at the same time")
    axes.yaxis.set_visible(False)
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(-0.008, 1.03),
        ncols=len(values),
        frameon=False,
        handlelength=1,
        handleheight=1,
    )
    clean(axes)
    title(
        figure,
        "Output tokens per second",
        "Higher is better. Over HTTP, 512 prompt tokens and 128 output tokens per request.",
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
            "speed": draw_speed(plt, speeds(results)),
            "startup": draw_startup(plt, {part: start_seconds(results, part) for part in STARTS}),
        }
        for name, figure in figures.items():
            paths.append(directory / f"{name}.svg")
            figure.savefig(paths[-1], metadata={"Date": None})
            plt.close(figure)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path, help="JSON result files, one or more parts")
    parser.add_argument("--output", type=Path, default=Path("docs/images"))
    args = parser.parse_args(argv)
    for path in draw(load(args.files), args.output):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
