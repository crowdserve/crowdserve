"""The command `crowdserve` and the search for a model."""

import subprocess
import sys

import pytest

import crowdserve
from crowdserve import cli
from crowdserve.model import hub


def test_version_and_help(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"crowdserve {crowdserve.__version__}\n"
    assert cli.main(["--help"]) == 0
    assert "crowdserve router" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["start"], ["--port", "1"]])
def test_unknown_command(argv, capsys):
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.startswith("usage: crowdserve")


@pytest.mark.parametrize("command", ["serve", "router"])
def test_help_of_a_command(command):
    result = subprocess.run(
        [sys.executable, "-m", "crowdserve", command, "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert result.stdout.startswith(f"usage: crowdserve {command} ")


def test_a_folder_is_used_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "snapshot_download", None)
    assert hub.find_model(str(tmp_path)) == (str(tmp_path), "Qwen/Qwen2.5-0.5B-Instruct")


def test_a_name_is_downloaded(monkeypatch):
    calls = []

    def download(name, allow_patterns):
        calls.append((name, allow_patterns))
        return "/cache/model"

    monkeypatch.setattr(hub, "snapshot_download", download)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    assert hub.find_model(name) == ("/cache/model", name)
    assert calls == [(name, hub.FILES)]


def test_models_that_cannot_be_found(monkeypatch):
    def download(name, allow_patterns):
        raise OSError("no network")

    monkeypatch.setattr(hub, "snapshot_download", download)
    for path in ("models/a/b", "./model", "/model", "model"):
        with pytest.raises(ValueError, match="does not exist"):
            hub.find_model(path)
    with pytest.raises(ValueError, match="cannot download a/b .* no network"):
        hub.find_model("a/b")
