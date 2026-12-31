#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-preview}
case "$mode" in
  preview) extra=(--dry-run) ;;
  push) extra=(); backup_root="/home/pi/.tree-dev-backups/$(date -u +%Y%m%dT%H%M%S)-$$" ;;
  *) echo 'Usage: bash scripts/pi-sync.sh [preview|push]' >&2; exit 2 ;;
esac
for project in lights web .; do
  excludes=()
  case "$project" in
    lights) remote_project=LED_tests ;;
    web) remote_project=http_server ;;
    .) remote_project=tree-pi; excludes=(--exclude='/lights/' --exclude='/web/') ;;
  esac
  if [[ "$mode" == push ]]; then
    extra=(--backup "--backup-dir=$backup_root/$project")
  fi
  test -d "$project" || { echo "Missing local $project" >&2; exit 1; }
  rsync -rltzc --omit-dir-times --itemize-changes \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=10' \
    --exclude='.git/' --exclude='.venv/' --exclude='venv/' --exclude='treeLED/' \
    --exclude='__pycache__/' --exclude='*.py[cod]' --exclude='.idea/' \
    --exclude='.local-backups/' --exclude='.agents/' --exclude='.aws/' \
    --exclude='.codex/' --exclude='.vscode/' --exclude='hardcopy.*' \
    "${excludes[@]}" "${extra[@]}" "$project/" "pi@tree-pi:/home/pi/$remote_project/"
done
