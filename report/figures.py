"""Draw the figure of the report from the saved results.

python report/figures.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"
SUITE = RESULTS / "2026-12-30-19cd9c1-suite.json"


def main() -> None:
    import matplotlib as mpl

    sys.path.insert(0, str(REPO / "benchmarks"))
    import plot_comparison as plots

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    with mpl.rc_context(plots.STYLE | {"pdf.fonttype": 42}):
        figure = plots.draw_crowd(plt, plots.crowd_seconds(suite))
        for text in list(figure.texts):
            text.remove()
        path = REPO / "report" / "crowd.pdf"
        figure.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    print(f"Saved {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
