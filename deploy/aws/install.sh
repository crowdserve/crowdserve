#!/usr/bin/env bash
set -euo pipefail
if [ $# -ne 2 ]; then
  echo "usage: deploy/aws/install.sh ADDRESS_OF_THE_SERVER SSH_KEY_FILE" >&2
  exit 2
fi
cd "$(dirname "$0")/../.."
[ -f deploy/aws/.env ] || { echo "run deploy/make_env.py first" >&2; exit 1; }

tar -c --exclude=__pycache__ crowdserve/__init__.py crowdserve/router deploy/aws |
  ssh -i "$2" -o StrictHostKeyChecking=accept-new "ubuntu@$1" \
    "mkdir -p crowdserve && tar -x -C crowdserve && sudo bash crowdserve/deploy/aws/setup.sh"
