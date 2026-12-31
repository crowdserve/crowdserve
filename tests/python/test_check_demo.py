"""The check of the public address (D-078), against stand-ins for the demo."""

import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

KEY = {"Authorization": "Bearer right"}


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "deploy"))
    module = __import__("check")
    monkeypatch.setattr(module, "FAILOVER_SECONDS", 0.5)
    yield module
    sys.modules.pop("check")
    sys.modules.pop("check_engines", None)


@contextmanager
def demo(script, choose, stats=404, asks_for_key=True):
    """A demo in which `choose(number of messages)` returns the engine and the route."""

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, body=b"", headers=()):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def refused(self):
            return asks_for_key and self.headers.get("Authorization") != KEY["Authorization"]

        def do_GET(self):
            self.answer(401 if self.refused() else stats)

        def do_POST(self):
            messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
            engine, route = choose(len(messages))
            if engine is None:
                self.answer(503)
                return
            reply = {"choices": [{"message": {"content": "reply"}}]}
            headers = [("x-crowdserve-replica", str(engine)), ("x-crowdserve-route", route)]
            self.answer(200, json.dumps(reply).encode(), headers)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever).start()
    try:
        yield script.Engine(f"http://127.0.0.1:{server.server_port}", KEY)
    finally:
        server.shutdown()
        server.server_close()


def test_key(script):
    with demo(script, None) as good:
        assert "refused (401)" in script.check_key(good)
    with (
        demo(script, None, asks_for_key=False) as open_to_all,
        pytest.raises(RuntimeError, match="no key got status 404"),
    ):
        script.check_key(open_to_all)
    with (
        demo(script, None, stats=200) as leaky,
        pytest.raises(RuntimeError, match="reached from outside"),
    ):
        script.check_key(leaky)


def test_second_turn(script):
    with demo(script, lambda turns: (1, "load" if turns == 1 else "prefix")) as good:
        assert script.check_second_turn(good) == "both turns of a chat went to EngineB"
    with (
        demo(script, lambda turns: (0 if turns == 1 else 1, "load")) as wrong,
        pytest.raises(RuntimeError, match=r"second turn: engine 1 \(load\)"),
    ):
        script.check_second_turn(wrong)


def test_failover(script):
    stopped = []
    with demo(script, lambda _: (1 if stopped else 0, "load")) as good:
        text = script.check_failover(good, stopped.append)
    assert stopped == ["EngineA"]
    assert text.startswith("EngineA was stopped, no request failed (")
    assert text.endswith(" by EngineB)")


def test_failover_that_fails(script):
    stopped = []
    with (
        demo(script, lambda _: (None if stopped else 0, "load")) as broken,
        pytest.raises(RuntimeError, match="status 503"),
    ):
        script.check_failover(broken, stopped.append)
    with (
        demo(script, lambda _: (0, "load")) as unchanged,
        pytest.raises(RuntimeError, match="EngineB never answered"),
    ):
        script.check_failover(unchanged, lambda _: None)


def test_missing_settings(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "ENV_FILE", tmp_path / ".env")
    assert script.main() == 2
    assert "make_env.py" in capsys.readouterr().err
