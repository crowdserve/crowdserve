"""The AWS server of the demo (D-078): its settings file and the order in which it starts."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DEPLOY = Path(__file__).parents[2] / "deploy"
TOKEN = "11111111-2222-3333-4444-555555555555"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the server runs Linux")


@pytest.fixture
def script(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEPLOY))
    module = __import__("make_env")
    urls = SimpleNamespace(from_name=lambda app, name: SimpleNamespace(get_url=lambda: url(name)))
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Server=urls))
    monkeypatch.setattr(module, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(module, "KEY_FILE", tmp_path / "key.json")
    monkeypatch.setattr(module, "ask_for_token", lambda: TOKEN)
    module.KEY_FILE.write_text(json.dumps({"Modal-Key": "wk-name", "Modal-Secret": "ws-hidden"}))
    yield module
    sys.modules.pop("make_env")
    sys.modules.pop("check_engines", None)


def url(name):
    return f"https://{name.lower()}.example"


def written(script):
    return dict(line.split("=", 1) for line in script.ENV_FILE.read_text().splitlines())


def test_settings_file(script, capsys):
    script.ENV_FILE.write_text("old")
    script.ENV_FILE.chmod(0o644)
    assert script.main(["--name", "my-demo"]) == 0
    values = written(script)
    assert len(values.pop("API_KEY")) == 48
    assert values == {
        "DOMAIN": "my-demo.duckdns.org",
        "DUCKDNS_TOKEN": TOKEN,
        "MODAL_KEY": "wk-name",
        "MODAL_SECRET": "ws-hidden",
        "REPLICAS": "http://127.0.0.1:8101,http://127.0.0.1:8102",
        "MINUTES_UNTIL_OFF": "120",
        "ENGINE_A": "https://enginea.example",
        "ENGINE_B": "https://engineb.example",
    }
    assert stat.S_IMODE(script.ENV_FILE.stat().st_mode) == 0o600
    out = capsys.readouterr().out
    assert not any(value in out for value in (TOKEN, "ws-hidden", written(script)["API_KEY"]))


def test_one_engine(script):
    script.main(["--name", "demo", "--engines", "1"])
    assert b"\r" not in script.ENV_FILE.read_bytes()
    assert written(script)["REPLICAS"] == "http://127.0.0.1:8101"


@pytest.mark.parametrize("token", ["", "$(reboot)", "a b"])
def test_strange_values_are_refused(script, monkeypatch, token):
    monkeypatch.setattr(script, "ask_for_token", lambda: token)
    with pytest.raises(SystemExit):
        script.main(["--name", "demo"])
    assert not script.ENV_FILE.exists()


def test_name_without_the_ending(script):
    with pytest.raises(SystemExit):
        script.main(["--name", "demo.duckdns.org"])


def start(tmp_path, **stand_ins):
    """Runs start.sh with stand-ins for the commands and returns what it called."""
    server, programs, calls = tmp_path / "aws", tmp_path / "bin", tmp_path / "calls"
    server.mkdir()
    programs.mkdir()
    (server / "start.sh").write_text((DEPLOY / "aws" / "start.sh").read_text())
    (server / ".env").write_text(
        f"DOMAIN=demo.duckdns.org\nDUCKDNS_TOKEN={TOKEN}\nMINUTES_UNTIL_OFF=120\n"
    )
    for name in ("shutdown", "curl", "docker"):
        program = programs / name
        action = stand_ins.get(name, "true")
        program.write_text(f'#!/usr/bin/env bash\necho "{name} $*" >> "{calls}"\n{action}\n')
        program.chmod(0o755)
    path = f"{programs}{os.pathsep}{os.environ['PATH']}"
    result = subprocess.run(
        ["bash", server / "start.sh"],
        env={"PATH": path},
        capture_output=True,
        text=True,
        check=False,
    )
    called = [line.split()[0] for line in calls.read_text().splitlines()]
    return result, called, calls.read_text()


def test_switch_off_is_planned_before_anything_starts(tmp_path):
    result, called, calls = start(tmp_path, curl="cat >&2; printf OK")
    assert result.returncode == 0
    assert called == ["shutdown", "curl", "docker"]
    assert calls.startswith("shutdown -h +120\n")
    assert f"domains=demo&token={TOKEN}&ip=" in result.stderr
    assert TOKEN not in calls


def test_nothing_starts_without_the_switch_off(tmp_path):
    result, called, _ = start(tmp_path, shutdown="exit 1", curl="printf OK")
    assert result.returncode != 0
    assert called == ["shutdown"]


def test_nothing_starts_when_the_name_is_refused(tmp_path):
    result, called, _ = start(tmp_path, curl="printf KO")
    assert result.returncode != 0
    assert called == ["shutdown", "curl"]
    assert "DuckDNS did not accept" in result.stderr
