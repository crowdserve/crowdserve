from __future__ import annotations

import argparse
import logging
import sys
from urllib.parse import urlsplit

import uvicorn

from crowdserve.router.app import create_app
from crowdserve.router.policy import POLICIES

PROG = "python -m crowdserve.router"
SHUTDOWN_TIMEOUT_SECONDS = 5


def parse_args(argv: list[str] | None = None, prog: str = PROG) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--replicas", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--policy", choices=POLICIES, default="prefix-aware")
    args = parser.parse_args(argv)

    args.replicas = [url.strip().rstrip("/") for url in args.replicas.split(",")]
    for url in args.replicas:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            parser.error(f"not an http(s) URL: {url!r}")
    if len(set(args.replicas)) != len(args.replicas):
        parser.error("--replicas lists the same replica twice")
    return args


def main(argv: list[str] | None = None, prog: str = PROG) -> None:
    args = parse_args(argv, prog)
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(
        create_app(args.replicas, args.policy),
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SECONDS,
        date_header=False,
        server_header=False,
    )


if __name__ == "__main__":
    sys.exit(main())
