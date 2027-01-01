#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ ! -x "$root/.venv-camera/bin/python" ]] || ! "$root/.venv-camera/bin/python" -c 'import plotly' 2>/dev/null; then
  bash "$root/scripts/setup.sh" camera
fi
exec "$root/.venv-camera/bin/python" "$root/scripts/coordinate_editor.py" "$@"
