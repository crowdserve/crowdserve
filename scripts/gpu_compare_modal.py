"""Compare CrowdServe with other engines on Modal and download the results (M11c, D-065).

`--quick` runs everything once, to find problems. Its numbers are only in the logs.

python -m modal run --detach scripts/gpu_compare_modal.py --quick
python -m modal run --detach scripts/gpu_compare_modal.py
python -m modal run --detach scripts/gpu_compare_modal.py --only http,size
python -m modal run scripts/gpu_compare_modal.py --download-only
"""

import sys
from pathlib import Path

import modal
from gpu_run_modal import (
    HOUR,
    REPO,
    RESULTS,
    WEIGHTS,
    base_image,
    new_run,
    print_outcome,
    results,
    run_logged,
    save_results,
    with_repo,
)

ENGINES = "/engines"
VLLM = "vllm==0.36.0"
SGLANG = "sglang==1.0.1"
NANO_VLLM_COMMIT = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"
NANO_VLLM = f"nano-vllm @ git+https://github.com/GeeeekExplorer/nano-vllm@{NANO_VLLM_COMMIT}"
FLASH_ATTENTION = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/"
    "flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
)
CUDA_TOOLKIT = (
    "COPY --from=nvidia/cuda:13.4.1-devel-ubuntu24.04 /usr/local/cuda-13.4 /usr/local/cuda"
)
PARTS = ("http", "in-process", "size", "startup-kept", "startup-deleted", "crowd")
QUICK = "--warmup-runs 0 --runs 1 --starts 1"


def install(engine: str, *packages: str) -> str:
    python = f"{ENGINES}/{engine}/bin/python"
    names = " ".join(f"'{package}'" for package in packages)
    return (
        f"uv venv --python 3.11 {ENGINES}/{engine} && "
        f"uv pip install --no-cache --compile-bytecode --python {python} {names}"
    )


engines_image = (
    base_image.pip_install("uv")
    .run_commands(install("vllm", VLLM))
    .run_commands(install("sglang", SGLANG))
    .run_commands(install("nano-vllm", "torch==2.8.0", FLASH_ATTENTION, NANO_VLLM))
    .dockerfile_commands(CUDA_TOOLKIT)
)
image = with_repo(engines_image).run_commands(
    install("crowdserve", f"crowdserve[cuda] @ file://{REPO}")
)
image = image.env({"PYTHONPATH": f"{REPO}/scripts", "NANO_VLLM_COMMIT": NANO_VLLM_COMMIT})
app = modal.App("crowdserve-comparison", image=image)


@app.function(gpu="A10", cpu=8, memory=32768, timeout=3 * HOUR, volumes={RESULTS: results})
def run_part(part: str, run: str, commit: str, quick: bool) -> int:
    folder = Path(RESULTS) / run
    save = "true" if quick else f"cp benchmarks/results/* {folder}/"
    command = (
        f"rm -rf benchmarks/results; code=0; python benchmarks/compare_engines.py "
        f"--model {WEIGHTS} --engines {ENGINES} --parts {part} {QUICK if quick else ''} "
        f"|| code=$?; {save}; exit $code"
    )
    return run_logged(command, folder, part, commit)


@app.function(timeout=8 * HOUR)
def run_parts(run: str, commit: str, parts: list[str], quick: bool) -> dict[str, int]:
    calls = {part: run_part.spawn(part, run, commit, quick) for part in parts}
    codes = {part: call.get() for part, call in calls.items()}
    print(f"exit codes: {codes}")
    return codes


@app.local_entrypoint()
def main(download_only: bool = False, only: str = "", quick: bool = False) -> None:
    if download_only:
        save_results()
        return

    parts = only.split(",") if only else list(PARTS)
    unknown = [part for part in parts if part not in PARTS]
    if unknown:
        sys.exit(f"unknown part {', '.join(unknown)}; choose from {', '.join(PARTS)}")

    run, commit = new_run()
    codes = run_parts.remote(run, commit, parts, quick)
    save_results()
    print_outcome(codes)
    sys.exit(0 if all(code == 0 for code in codes.values()) else 1)
