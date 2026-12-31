"""Count equal requests in WildChat-1M on Modal and save the report. It needs no GPU.

python -m modal run scripts/count_repeats_modal.py
"""

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
DATASET = "allenai/WildChat-1M"
FOLDER = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub", "pyarrow")
    .run_commands(
        f"hf download {DATASET} --repo-type dataset --include '*.parquet' --local-dir {FOLDER}"
    )
    .add_local_file(REPO / "benchmarks" / "count_repeats.py", "/root/count_repeats.py")
)
app = modal.App("crowdserve-count-repeats", image=image)


@app.function(cpu=8, memory=32768, timeout=3600)
def count() -> dict:
    output = Path("/tmp/result.json")
    command = [sys.executable, "/root/count_repeats.py", "--data", FOLDER, "--json", str(output)]
    subprocess.run(command, check=True)
    return json.loads(output.read_text())


@app.local_entrypoint()
def main() -> None:
    sys.path.insert(0, str(REPO / "benchmarks"))
    from count_repeats import report

    result = count.remote()
    text = report(result)
    name = f"{datetime.now(UTC):%Y-%m-%d}-equal-requests"
    results = REPO / "benchmarks" / "results"
    (results / f"{name}.md").write_text(text + "\n")
    (results / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(text)
    print(f"saved benchmarks/results/{name}.md and .json")
