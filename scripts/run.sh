#!/usr/bin/env bash
# Every entry point resolves its checkout and working directory independently.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:-help}
[[ $# -eq 0 ]] || shift
case "$mode" in
  help|-h|--help)
    echo 'Usage: bash scripts/run.sh {web|lights|socket|calibration-server|generate-commands} [arguments]'
    exit 0 ;;
  web) program=web/tree.py; cwd=web; hardware=true ;;
  lights) program=lights/animation_test.py; cwd=lights; hardware=true ;;
  socket) program=lights/socket_test.py; cwd=lights; hardware=true ;;
  calibration-server) program=lights/positions_server.py; cwd=lights; hardware=true ;;
  generate-commands) program=lights/gen_commands.py; cwd=web; hardware=false ;;
  *) echo "Unknown program: $mode" >&2; exit 2 ;;
esac
python="$root/.venv/bin/python"
[[ -x "$python" ]] || { echo 'Run bash scripts/setup.sh pi first.' >&2; exit 1; }
if [[ "$mode" == lights ]]; then
  for argument in "$@"; do
    if [[ "$argument" == -s || "$argument" == --socket ]]; then hardware=false; fi
  done
fi
if "$hardware"; then
  if [[ $EUID -ne 0 ]]; then
    exec sudo -n bash "$root/scripts/run.sh" "$mode" "$@"
  fi
  # One owner for web/animation/socket/calibration. FD is inherited by children.
  exec 9>/run/lock/tree-lights.lock
  flock -n 9 || { echo 'Another tree program is running. Stop it before starting this one.' >&2; exit 1; }
fi
cd "$root/$cwd"
exec "$python" "$root/$program" "$@"
