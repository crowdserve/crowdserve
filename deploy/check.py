"""Checks the demo at its public address, from our own computer (D-078).

python deploy/check.py

It reads the address and the keys from `deploy/aws/.env` and prints none of them. The last check
stops one engine to see that the other one takes over; Modal starts it again by itself.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from check_engines import APP, Engine, check_streaming, check_waking, run_checks

ENV_FILE = Path(__file__).parent / "aws" / ".env"
ENGINE_NAMES = ("EngineA", "EngineB")
REPLY_TOKENS = 32
HOP_REQUESTS = 9
FAILOVER_SECONDS = 15


def read_settings() -> dict[str, str]:
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines)


def chat(demo: Engine, messages: list[dict[str, str]]) -> tuple[int, str, str]:
    """The engine that answered, the way the router chose it, and the reply."""
    body = {"messages": messages, "max_tokens": REPLY_TOKENS, "temperature": 0}
    headers = demo.key | {"Content-Type": "application/json"}
    with demo.connection() as connection:
        connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        response = connection.getresponse()
        text = response.read()
        if response.status != 200:
            raise RuntimeError(f"status {response.status}: {text[:300]!r}")
        reply = json.loads(text)["choices"][0]["message"]["content"]
        replica, route = (response.headers[f"x-crowdserve-{name}"] for name in ("replica", "route"))
        return int(replica), route, reply


def question(text: str) -> list[dict[str, str]]:
    """A question that nobody has asked before, so the router knows no engine for it."""
    return [{"role": "user", "content": f"{uuid.uuid4().hex} {text}"}]


def check_key(demo: Engine) -> str:
    for name, key in {"no key": {}, "a wrong key": {"Authorization": "Bearer wrong"}}.items():
        stranger = Engine(demo.address.geturl(), key)
        status, _ = stranger.get("/v1/chat/completions")
        if status != 401:
            raise RuntimeError(f"a request with {name} got status {status}")
    status, _ = demo.get("/stats")
    if status != 404:
        raise RuntimeError(f"/stats can be reached from outside, status {status}")
    return "requests without the right key are refused (401), /stats is hidden (404)"


def check_second_turn(demo: Engine) -> str:
    messages = question("Tell me three facts about lighthouses. " * 5)
    first, _, reply = chat(demo, messages)
    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "Go on."}]
    second, route, _ = chat(demo, messages)
    if (first, "prefix") != (second, route):
        raise RuntimeError(f"first turn: engine {first}, second turn: engine {second} ({route})")
    return f"both turns of a chat went to {ENGINE_NAMES[first]}"


def check_extra_hop(demo: Engine, direct: Engine) -> str:
    seconds: dict[str, list[float]] = {"aws": [], "modal": []}
    direct.stream(2)
    for _ in range(HOP_REQUESTS):
        seconds["aws"].append(demo.stream(2)[0])
        seconds["modal"].append(direct.stream(2)[0])
    aws, modal = (statistics.median(times) * 1000 for times in seconds.values())
    return f"first text after {aws:.0f} ms through AWS, {modal:.0f} ms directly from Modal"


def check_failover(demo: Engine, stop_engine: Callable[[str], None]) -> str:
    stopped, _, _ = chat(demo, question("Hello!"))
    stop_engine(ENGINE_NAMES[stopped])
    answered: Counter[str] = Counter()
    started = time.perf_counter()
    while time.perf_counter() - started < FAILOVER_SECONDS:
        replica, _, _ = chat(demo, question("Hello!"))
        answered[ENGINE_NAMES[replica]] += 1
        time.sleep(0.2)
    other = ENGINE_NAMES[1 - stopped]
    if not answered[other]:
        raise RuntimeError(f"{ENGINE_NAMES[stopped]} was stopped, but {other} never answered")
    counts = ", ".join(f"{count} by {name}" for name, count in answered.items())
    return f"{ENGINE_NAMES[stopped]} was stopped, no request failed ({counts})"


def stop_engine(name: str) -> None:
    import modal

    for container in modal.Server.from_name(APP, name)._experimental_list_containers():
        command = ["container", "stop", "--yes", container.container_id]
        subprocess.run([sys.executable, "-m", "modal", *command], check=True, capture_output=True)


def main() -> int:
    if not ENV_FILE.exists():
        print(f"{ENV_FILE} is missing, deploy/make_env.py writes it", file=sys.stderr)
        return 2
    settings = read_settings()
    demo = Engine(
        f"https://{settings['DOMAIN']}", {"Authorization": f"Bearer {settings['API_KEY']}"}
    )
    modal_key = {"Modal-Key": settings["MODAL_KEY"], "Modal-Secret": settings["MODAL_SECRET"]}
    engines = [Engine(settings[name], modal_key) for name in ("ENGINE_A", "ENGINE_B")]
    checks = {
        "waking": lambda: check_waking(demo),
        "waking EngineA": lambda: check_waking(engines[0]),
        "key": lambda: check_key(demo),
        "streaming": lambda: check_streaming(demo),
        "second turn": lambda: check_second_turn(demo),
        "extra hop": lambda: check_extra_hop(demo, engines[0]),
    }
    if "," in settings["REPLICAS"]:
        checks["waking EngineB"] = lambda: check_waking(engines[1])
        checks["failover"] = lambda: check_failover(demo, stop_engine)
    hidden = [settings[name] for name in ("API_KEY", "MODAL_KEY", "MODAL_SECRET", "DUCKDNS_TOKEN")]
    return 0 if run_checks(checks, hidden) else 1


if __name__ == "__main__":
    sys.exit(main())
