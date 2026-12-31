import tomllib
from pathlib import Path

import crowdserve

REPO = Path(__file__).parents[2]


def test_version() -> None:
    assert crowdserve.__version__


def test_the_engines_on_modal_get_every_file_of_the_build():
    settings = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    readme = settings["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]["fragments"]
    files = [*settings["project"]["license-files"], *(part["path"] for part in readme)]
    script = (REPO / "deploy" / "modal_engines.py").read_text(encoding="utf-8")
    for name in [*files, "pyproject.toml", "CMakeLists.txt"]:
        assert f'"{name}"' in script
