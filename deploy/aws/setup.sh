#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
chmod 600 .env

apt-get -o DPkg::Lock::Timeout=300 update -q
apt-get -o DPkg::Lock::Timeout=300 install -qy docker.io docker-buildx docker-compose-v2
docker compose build
cp crowdserve-demo.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable crowdserve-demo
if ! systemctl restart crowdserve-demo; then
  journalctl -u crowdserve-demo -n 20 --no-pager >&2
  exit 1
fi
docker compose ps
