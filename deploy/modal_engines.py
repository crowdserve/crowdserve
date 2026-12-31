"""Two CrowdServe engines on Modal, each with its own address and its own A10.

python -m modal deploy deploy/modal_engines.py
python deploy/check_engines.py
python -m modal app stop crowdserve-engines

An engine sleeps and costs nothing until somebody sends a request with a Modal key.
"""

import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP = "crowdserve-engines"
REPO = Path(__file__).resolve().parents[1]
WEIGHTS = "/weights"
PORT = 8000
SERVER = (
    f"python -m crowdserve.server --model {WEIGHTS} --host 0.0.0.0 --port {PORT} --shared-replies"
)
IDLE_SECONDS_UNTIL_SLEEP = 60
START_LIMIT_SECONDS = 300

needed = modal.FilePatternMatcher(
    "pyproject.toml",
    "CMakeLists.txt",
    "README.md",
    "LICENSE",
    "csrc/**",
    "crowdserve/**",
    "!**/__pycache__",
)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.16.0", "transformers==5.27.1", "triton==3.9.0", "huggingface_hub")
    .run_commands(f"hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir {WEIGHTS}")
    .add_local_dir(REPO, "/repo", copy=True, ignore=~needed)
    .run_commands("pip install /repo")
)
app = modal.App(APP, image=image)
engine = app.server(
    gpu="A10",
    cpu=4,
    memory=8192,
    port=PORT,
    max_containers=1,
    scaledown_window=IDLE_SECONDS_UNTIL_SLEEP,
    startup_timeout=START_LIMIT_SECONDS,
    routing_region="us-east",
)


def is_ready() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


class Engine:
    """Starts the server with the container, and lets it finish before the container ends."""

    @modal.enter()
    def start(self) -> None:
        self.server = subprocess.Popen(SERVER.split())
        while not is_ready():
            if self.server.poll() is not None:
                raise RuntimeError("the server stopped while it was starting")
            time.sleep(0.1)

    @modal.exit()
    def stop(self) -> None:
        self.server.terminate()
        self.server.wait()


@engine
class EngineA(Engine):
    pass


@engine
class EngineB(Engine):
    pass
