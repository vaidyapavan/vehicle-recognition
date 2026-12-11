#!/usr/bin/env bash
# Stop the application. Leaves the database running.   scripts/stop.sh [--demo]
set -euo pipefail
cd "$(dirname "$0")/.."
name=vrs; [[ "${1:-}" == --demo ]] && name=vrs_demo
pidfile="logs/$name.pid"
# Only ever stops this application: the process id has to belong to it.
if [[ -f $pidfile ]] && grep -qa src.api.app "/proc/$(cat "$pidfile")/cmdline" 2>/dev/null; then
  pid=$(cat "$pidfile"); kill "$pid"
  for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$pid" 2>/dev/null && { echo "Process $pid did not stop"; exit 1; }
  echo "Stopped"
else echo "Not running"; fi
rm -f "$pidfile"
