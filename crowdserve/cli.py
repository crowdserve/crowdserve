"""The command `crowdserve`."""

import sys
from importlib import import_module

from crowdserve import __version__

COMMANDS = {"serve": "crowdserve.server", "router": "crowdserve.router.__main__"}
USAGE = """usage: crowdserve [--version] {serve,router} ...

  crowdserve serve     start a server with an OpenAI-compatible API
  crowdserve router    start a router in front of several servers

`crowdserve serve --help` and `crowdserve router --help` list the options."""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    first = argv[0] if argv else ""
    if first == "--version":
        print(f"crowdserve {__version__}")
        return 0
    if first in ("-h", "--help"):
        print(USAGE)
        return 0
    if first not in COMMANDS:
        print(USAGE, file=sys.stderr)
        return 2
    return import_module(COMMANDS[first]).main(argv[1:], prog=f"crowdserve {first}") or 0
