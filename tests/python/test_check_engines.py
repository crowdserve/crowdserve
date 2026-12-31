"""The check of a deployed engine (D-077), against a real server and against broken ones."""

import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_server import serve

KEY = {"Modal-Key": "wk-name", "Modal-Secret": "ws-hidden"}


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "deploy"))
    module = __import__("check_engines")
    monkeypatch.setattr(module, "PROMPT", "1000 1001")
    yield module
    sys.modules.pop("check_engines")


@contextmanager
def stand_in(running=0, asks_for_key=True, asleep=0):
    """An engine whose replies arrive all at once. It answers 503 `asleep` times."""
    refusals = [503] * asleep

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, body=b""):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if asks_for_key and dict(self.headers).get("Modal-Secret") != KEY["Modal-Secret"]:
                self.answer(401)
            elif refusals:
                self.answer(refusals.pop())
            else:
                self.answer(200, json.dumps({"num_running": running}).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            event = b"data: " + json.dumps({"choices": [{"text": "a"}]}).encode() + b"\n\n"
            self.answer(200, event * 50 + b"data: [DONE]\n\n")

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_real_server(script, tiny_checkpoint, monkeypatch):
    monkeypatch.setattr(script, "STREAM_LEAST_SECONDS", 0.01)
    with serve(tiny_checkpoint) as running:
        engine = script.Engine(f"http://127.0.0.1:{running.port}", KEY)
        assert "1 x 200" in script.check_waking(engine)
        assert "pieces, first after" in script.check_streaming(engine)
        assert "the engine was free" in script.check_leaving(engine)
        assert "from here" in script.check_distance(engine)
        with pytest.raises(RuntimeError, match="without the key got status 200"):
            script.check_key(engine)


def test_waking_counts_the_answers_and_says_that_it_waits(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "NEWS_SECONDS", 0)
    with stand_in(asleep=2) as url:
        text = script.check_waking(script.Engine(url, KEY))
    assert text.endswith("answers until then: 2 x 503, 1 x 200")
    assert capsys.readouterr().out.count("last answer: 503") == 2


def test_refused_key_ends_the_waiting(script):
    with stand_in() as url, pytest.raises(RuntimeError, match=r"the key is refused \(401\)"):
        script.check_waking(script.Engine(url, {"Modal-Key": "wk-other", "Modal-Secret": "ws-old"}))


def test_every_check_runs_although_some_fail(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "FREE_LIMIT_SECONDS", 0.1)
    with stand_in(running=1) as url:
        assert not script.run(script.Engine(url, KEY), lambda: 0)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0].split(None, 1) for line in lines] == [
        ["ok", "key"],
        ["ok", "waking"],
        ["FAILED", "streaming"],
        ["FAILED", "leaving"],
        ["ok", "distance"],
        ["ok", "sleeping"],
        ["ok", "waking again"],
        ["FAILED", "streaming again"],
    ]
    assert "does not arrive piece by piece" in lines[2]
    assert "still computing" in lines[3]
    assert not any(secret in line for line in lines for secret in KEY.values())


def test_nothing_is_ok_when_the_key_is_refused(script, capsys):
    with stand_in() as url:
        engine = script.Engine(url, {"Modal-Key": "wk-other", "Modal-Secret": "ws-old"})
        assert not script.run(engine, lambda: 0)
        with pytest.raises(RuntimeError, match="status 401"):
            script.check_distance(engine)
    lines = capsys.readouterr().out.splitlines()
    assert [line[:8].strip() for line in lines] == ["ok", "FAILED", ""]
    assert "allowed first" in lines[1]


def test_errors_never_show_the_key(script, monkeypatch, capsys):
    def fail(engine):
        raise RuntimeError(f"not found: {engine.key}")

    monkeypatch.setattr(script, "check_streaming", fail)
    with stand_in() as url:
        script.run(script.Engine(url, KEY), lambda: 0)
    out = capsys.readouterr().out
    assert "FAILED  streaming: not found" in out
    assert not any(value in out for value in KEY.values())


def test_engine_that_never_sleeps(script, monkeypatch):
    monkeypatch.setattr(script, "SLEEP_LIMIT_SECONDS", 0)
    with pytest.raises(RuntimeError, match="still awake"):
        script.check_sleeping(lambda: 1)


def test_missing_key_file(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "KEY_FILE", tmp_path / "none.json")
    with pytest.raises(SystemExit):
        script.main([])
    assert "none.json is missing" in capsys.readouterr().err
