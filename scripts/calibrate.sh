#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  exec python3 "$root/scripts/calibrate.py" --help
fi
if [[ ! -x "$root/.venv-camera/bin/python" ]] || ! "$root/.venv-camera/bin/python" -c 'import cv2, numpy' 2>/dev/null; then
  bash "$root/scripts/setup.sh" camera
fi
exec "$root/.venv-camera/bin/python" "$root/scripts/calibrate.py" "$@"
