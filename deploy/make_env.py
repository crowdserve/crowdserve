"""Writes the settings and keys of the AWS server into `deploy/aws/.env`, which git ignores (D-078).

python deploy/make_env.py --name NAME_AT_DUCKDNS

It takes the Modal key from `deploy/.env.json`, asks for the DuckDNS token and makes a new API key.
Nothing here prints a key.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import secrets
import sys
from pathlib import Path

from check_engines import APP, KEY_FILE

ENV_FILE = Path(__file__).parent / "aws" / ".env"
ENGINES = {
    "ENGINE_A": ("EngineA", "http://127.0.0.1:8101"),
    "ENGINE_B": ("EngineB", "http://127.0.0.1:8102"),
}
MINUTES_UNTIL_OFF = 120


def ask_for_token() -> str:
    """Hides the token while it is typed. Git Bash on Windows cannot do that in every version."""
    if sys.stdin.isatty():
        return getpass.getpass("DuckDNS token (it stays invisible): ").strip()
    return input("DuckDNS token: ").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="the name at DuckDNS, without .duckdns.org")
    parser.add_argument("--engines", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9-]+", args.name):
        parser.error("--name is only the part before .duckdns.org, in small letters")
    if not KEY_FILE.exists():
        parser.error(f"{KEY_FILE} is missing, see deploy/check_engines.py")
    created = json.loads(KEY_FILE.read_text(encoding="utf-8"))

    import modal

    values = {
        "DOMAIN": f"{args.name}.duckdns.org",
        "DUCKDNS_TOKEN": ask_for_token(),
        "API_KEY": secrets.token_hex(24),
        "MODAL_KEY": created["Modal-Key"],
        "MODAL_SECRET": created["Modal-Secret"],
        "REPLICAS": ",".join([local for _, local in ENGINES.values()][: args.engines]),
        "MINUTES_UNTIL_OFF": str(MINUTES_UNTIL_OFF),
    }
    for variable, (name, _) in ENGINES.items():
        values[variable] = modal.Server.from_name(APP, name).get_url()
    for variable, value in values.items():
        if not re.fullmatch(r"[\w.:/,-]+", value):
            parser.error(f"{variable} is empty or has a character that does not belong there")

    ENV_FILE.unlink(missing_ok=True)
    file_number = os.open(ENV_FILE, os.O_WRONLY | os.O_CREAT, 0o600)
    with open(file_number, "w", encoding="utf-8", newline="\n") as file:
        file.writelines(f"{variable}={value}\n" for variable, value in values.items())
    print(f"wrote {ENV_FILE}; the key for users of the demo is API_KEY in this file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
