#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

INTERVAL_SECONDS="${1:-60}"
STATUS_LOG="logs/monitor_status.log"

while true; do
  {
    echo "=== $(date -Iseconds) ==="
    echo "-- running evaluate processes --"
    ps -eo pid,etimes,%cpu,%mem,cmd | grep 'scripts/evaluate.py' | grep -v grep || echo "none"
    echo "-- latest results.jsonl --"
    tail -n 5 logs/results.jsonl 2>/dev/null || echo "no results yet"
    echo
  } >> "$STATUS_LOG"
  sleep "$INTERVAL_SECONDS"
done
