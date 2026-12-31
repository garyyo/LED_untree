#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
role=${1:-pi}
case "$role" in
  pi) envdir=.venv; requirements=requirements-pi.txt ;;
  camera) envdir=.venv-camera; requirements=requirements-camera.txt ;;
  *) echo 'Usage: bash scripts/setup.sh [pi|camera]' >&2; exit 2 ;;
esac
if ! python3 -m venv "$root/$envdir"; then
  echo 'Install venv support first: sudo apt install python3-venv python3-dev build-essential' >&2
  exit 1
fi
"$root/$envdir/bin/python" -m pip install --upgrade pip
"$root/$envdir/bin/python" -m pip install -r "$root/$requirements"
printf 'Environment ready: %s/%s\nNo application has been started.\n' "$root" "$envdir"
