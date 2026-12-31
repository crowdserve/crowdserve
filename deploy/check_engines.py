"""Checks one engine of `modal_engines.py`, above all what Modal's documentation leaves open (D-077).

python -m modal workspace proxy-tokens create --name crowdserve-demo --json > deploy/.env.json
python deploy/check_engines.py

The first command writes the Modal key into a file that git ignores. Nothing here prints the key.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import itertools
import json
import statistics
import sys
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from urllib.parse import urlsplit

APP = "crowdserve-engines"
KEY_FILE = Path(__file__).with_name(".env.json")
PROMPT = "Write a long story about a lighthouse."
WAKE_LIMIT_SECONDS = 600
SLEEP_LIMIT_SECONDS = 600
NEWS_SECONDS = 10
ANSWER_LIMIT_SECONDS = 30
FREE_LIMIT_SECONDS = 3
STREAM_TOKENS = 400
STREAM_LEAST_SECONDS = 0.5
LONG_REPLY_TOKENS = 3000
PINGS = 20


class Engine:
    """HTTP requests to one engine, with the Modal key."""

    def __init__(self, url: str, key: dict[str, str]):
        self.address = urlsplit(url)
        self.key = key

    @contextlib.contextmanager
    def connection(self, timeout: float = 60) -> Iterator[http.client.HTTPConnection]:
        secure = self.address.scheme == "https"
        kind = http.client.HTTPSConnection if secure else http.client.HTTPConnection
        connection = kind(self.address.netloc, timeout=timeout)
        try:
            yield connection
        finally:
            connection.close()

    def get(self, path: str, with_key: bool = True, timeout: float = 60) -> tuple[int, bytes]:
        with self.connection(timeout) as connection:
            connection.request("GET", path, headers=self.key if with_key else {})
            response = connection.getresponse()
            return response.status, response.read()

    def stream(self, tokens: int, leave_after: int | None = None) -> list[float]:
        """Seconds until each piece of text; leaves early after `leave_after` pieces."""
        body = {"prompt": PROMPT, "max_tokens": tokens, "ignore_eos": True, "temperature": 0}
        headers = self.key | {"Content-Type": "application/json"}
        seconds: list[float] = []
        with self.connection() as connection:
            connection.connect()
            started = time.perf_counter()
            connection.request(
                "POST", "/v1/completions", json.dumps(body | {"stream": True}), headers
            )
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"status {response.status}: {response.read(500)!r}")
                for line in response:
                    if line.startswith(b"data: {") and json.loads(line[6:])["choices"][0]["text"]:
                        seconds.append(time.perf_counter() - started)
                        if len(seconds) == leave_after:
                            break
        return seconds


def check_key(engine: Engine) -> str:
    status, _ = engine.get("/health", with_key=False)
    if status not in (401, 403):
        raise RuntimeError(f"a request without the key got status {status}")
    return f"a request without the key is refused ({status})"


def check_waking(engine: Engine) -> str:
    started = time.perf_counter()
    answers: list[str] = []
    news = 1
    while time.perf_counter() - started < WAKE_LIMIT_SECONDS:
        try:
            status, _ = engine.get("/health", timeout=ANSWER_LIMIT_SECONDS)
            answers.append(str(status))
        except (OSError, http.client.HTTPException) as error:
            answers.append(type(error).__name__)
        seconds = time.perf_counter() - started
        if answers[-1] in ("401", "403"):
            raise RuntimeError(
                f"the key is refused ({answers[-1]}). It may have to be allowed first: "
                "python -m modal workspace proxy-tokens allow ID_OF_THE_KEY main"
            )
        if answers[-1] == "200":
            kinds = ", ".join(f"{answers.count(kind)} x {kind}" for kind in dict.fromkeys(answers))
            return f"awake after {seconds:.1f} s, answers until then: {kinds}"
        if seconds > news * NEWS_SECONDS:
            print(f"        waiting for {seconds:.0f} s, last answer: {answers[-1]}", flush=True)
            news += 1
        time.sleep(1)
    raise RuntimeError(f"not awake after {WAKE_LIMIT_SECONDS} s, last answers: {answers[-5:]}")


def check_streaming(engine: Engine) -> str:
    seconds = engine.stream(STREAM_TOKENS)
    first, last = seconds[0], seconds[-1]
    gaps = [after - before for before, after in itertools.pairwise(seconds)]
    found = (
        f"{len(seconds)} pieces, first after {first * 1000:.0f} ms, last after {last * 1000:.0f} "
        f"ms, median gap {statistics.median(gaps) * 1000:.1f} ms, longest {max(gaps) * 1000:.0f} ms"
    )
    if last - first < STREAM_LEAST_SECONDS:
        raise RuntimeError(f"the text does not arrive piece by piece: {found}")
    return found


def check_leaving(engine: Engine) -> str:
    engine.stream(LONG_REPLY_TOKENS, leave_after=5)
    left = time.perf_counter()
    while True:
        running = json.loads(engine.get("/stats")[1])["num_running"]
        seconds = time.perf_counter() - left
        if running == 0:
            return f"the engine was free {seconds:.2f} s after the client left"
        if seconds > FREE_LIMIT_SECONDS:
            raise RuntimeError(f"still computing {seconds:.1f} s after the client left")
        time.sleep(0.05)


def check_distance(engine: Engine) -> str:
    with engine.connection() as connection:
        times = []
        for _ in range(PINGS):
            started = time.perf_counter()
            connection.request("GET", "/health", headers=engine.key)
            response = connection.getresponse()
            response.read()
            if response.status != 200:
                raise RuntimeError(f"status {response.status}")
            times.append(time.perf_counter() - started)
    return f"an empty request takes {statistics.median(times) * 1000:.0f} ms from here"


def check_sleeping(count_containers: Callable[[], int]) -> str:
    started = time.perf_counter()
    while time.perf_counter() - started < SLEEP_LIMIT_SECONDS:
        if count_containers() == 0:
            return f"asleep {time.perf_counter() - started:.0f} s after the last request"
        time.sleep(5)
    raise RuntimeError(f"still awake {SLEEP_LIMIT_SECONDS} s after the last request")


def run(engine: Engine, count_containers: Callable[[], int]) -> bool:
    checks: dict[str, Callable[[], str]] = {
        "key": lambda: check_key(engine),
        "waking": lambda: check_waking(engine),
        "streaming": lambda: check_streaming(engine),
        "leaving": lambda: check_leaving(engine),
        "distance": lambda: check_distance(engine),
        "sleeping": lambda: check_sleeping(count_containers),
        "waking again": lambda: check_waking(engine),
        "streaming again": lambda: check_streaming(engine),
    }
    return run_checks(checks, engine.key.values())


def run_checks(checks: dict[str, Callable[[], str]], hidden: Collection[str]) -> bool:
    good = True
    for name, check in checks.items():
        try:
            print(f"ok      {name}: {check()}", flush=True)
        except Exception as error:  # noqa: BLE001
            good = False
            reason = str(error) or type(error).__name__
            for value in hidden:
                reason = reason.replace(value, "(hidden)")
            print(f"FAILED  {name}: {reason}", flush=True)
            if name.startswith("waking"):
                print("        the remaining checks need an engine that is awake", flush=True)
                break
    return good


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="EngineA", choices=("EngineA", "EngineB"))
    args = parser.parse_args(argv)
    if not KEY_FILE.exists():
        parser.error(f"{KEY_FILE} is missing, the first command in this file creates it")
    created = json.loads(KEY_FILE.read_text(encoding="utf-8"))
    key = {name: created[name] for name in ("Modal-Key", "Modal-Secret")}

    import modal

    server = modal.Server.from_name(APP, args.engine)
    engine = Engine(server.get_url(), key)
    return 0 if run(engine, lambda: len(server._experimental_list_containers())) else 1


if __name__ == "__main__":
    sys.exit(main())
