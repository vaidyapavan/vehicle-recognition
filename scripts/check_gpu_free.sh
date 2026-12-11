#!/usr/bin/env bash
# Report free VRAM. Exits 1 if it is under the limit (default 12 GB).
# Usage: scripts/check_gpu_free.sh [min_free_gb]
set -euo pipefail
min_gb="${1:-12}"
read -r total used free < <(nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits -i 0 | tr -d ',')
printf 'GPU 0 VRAM (MiB): total=%s used=%s free=%s\n' "$total" "$used" "$free"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
if (( free < min_gb * 1024 )); then
  echo "STOP: under ${min_gb} GB free. Ask before starting a GPU job." >&2
  exit 1
fi
