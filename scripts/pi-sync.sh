#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-preview}
# Override for another Pi; destination is one checkout, matching Git.
host=${TREE_PI_HOST:-pi@tree-pi}
remote=${TREE_PI_DIR:-/home/pi/tree-pi}
[[ "$remote" =~ ^/[a-zA-Z0-9_./-]+$ && "$remote" != / ]] || { echo 'Invalid TREE_PI_DIR' >&2; exit 2; }
case "$mode" in
  preview) extra=(--dry-run) ;;
  push) extra=(--backup "--backup-dir=${remote%/*}/.tree-dev-backups/$(date -u +%Y%m%dT%H%M%S)-$$") ;;
  *) echo 'Usage: bash scripts/pi-sync.sh [preview|push]' >&2; exit 2 ;;
esac
rsync -rltzc --omit-dir-times --itemize-changes \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=10' \
  --exclude='.git/' --exclude='.venv*/' --exclude='venv/' --exclude='treeLED/' \
  --exclude='__pycache__/' --exclude='*.py[cod]' --exclude='.idea/' \
  --exclude='.local-backups/' --exclude='.agents/' --exclude='.aws/' \
  --exclude='.codex/' --exclude='.vscode/' --exclude='hardcopy.*' \
  --exclude='/calibration-runs/' \
  "${extra[@]}" ./ "$host:$remote/"
