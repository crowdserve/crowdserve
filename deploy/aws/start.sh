#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .env

shutdown -h "+$MINUTES_UNTIL_OFF"

update="https://www.duckdns.org/update?domains=${DOMAIN%.duckdns.org}&token=$DUCKDNS_TOKEN&ip="
answer=$(printf 'url = "%s"\n' "$update" | curl -4 -fsS --retry 5 --retry-all-errors --config -)
if [ "$answer" != OK ]; then
  echo "DuckDNS did not accept the name or the token" >&2
  exit 1
fi

docker compose up --detach
