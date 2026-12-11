#!/usr/bin/env bash
# Start the application in the background, and wait until it is ready.
#   scripts/start.sh           the real system, http://localhost:8770
#   scripts/start.sh --demo    demonstration data, http://localhost:8771
set -euo pipefail
cd "$(dirname "$0")/.."
name=vrs
if [[ "${1:-}" == --demo ]]; then name=vrs_demo; export VRS_DB_NAME=vrs_demo VRS_PORT=8771 VRS_HOST=127.0.0.1; fi
port="${VRS_PORT:-$(sed -n 's/^VRS_PORT=//p' .env 2>/dev/null)}"; port="${port:-8770}"
pidfile="logs/$name.pid"
mkdir -p logs
[[ -f .env ]] || scripts/setup.sh
if [[ -f $pidfile ]] && grep -qa src.api.app "/proc/$(cat "$pidfile")/cmdline" 2>/dev/null; then echo "Already running: http://localhost:$port"; exit 0; fi
docker compose up -d --wait db >/dev/null 2>&1
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if (( free < 4000 )); then echo "Only $free MB of graphics memory is free, and the models need about 4000. Not starting."; exit 1; fi
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
nohup "$HOME/miniforge3/envs/vrs/bin/python" -m src.api.app >> "logs/$name.log" 2>&1 < /dev/null &
echo $! > "$pidfile"
echo "Starting. Loading the models takes about 30 seconds."
for _ in $(seq 120); do
  if curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; then echo "Ready: http://localhost:$port"; exit 0; fi
  kill -0 "$(cat "$pidfile")" 2>/dev/null || { echo "It stopped. The last lines of logs/$name.log:"; tail -15 "logs/$name.log"; exit 1; }
  sleep 1
done
echo "Not ready after two minutes. See logs/$name.log"; exit 1
