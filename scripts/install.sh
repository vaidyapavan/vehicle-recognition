#!/usr/bin/env bash
# Install everything on a new machine: Python environments, models, database. Safe to run again, and carries on where it stopped.
# Needs an NVIDIA card and Docker. Uses no sudo. Downloads about 6 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
stop() { echo; echo "STOPPED: $1" >&2; exit 1; }

echo "1 of 5  Checking this machine"
[[ $(uname -sm) == "Linux x86_64" ]] || stop "This needs Linux. On Windows, install WSL2 with Ubuntu and run it there."
for c in curl docker nvidia-smi sha256sum; do command -v "$c" >/dev/null || stop "$c is missing. See 'What you need' in README.md."; done
nvidia-smi >/dev/null 2>&1 || stop "nvidia-smi does not work. Install the NVIDIA driver."
docker compose version >/dev/null 2>&1 || stop "Docker Compose is missing."
docker info >/dev/null 2>&1 || stop "Docker is not running, or you may not use it. Try: sudo usermod -aG docker \$USER, then sign out and in again."
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
(( total >= 5500 )) || stop "The graphics card has $total MB of memory, and this needs a card with 6 GB."

echo "2 of 5  Python (Miniforge, in ~/miniforge3)"
CONDA="$HOME/miniforge3"
if [[ ! -x $CONDA/bin/conda ]]; then
  tmp=$(mktemp -d)
  curl -fL --retry 5 -o "$tmp/miniforge.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$tmp/miniforge.sh" -b -p "$CONDA"
  rm -rf "$tmp"
fi

echo "3 of 5  Python packages. This is the long part"
for e in vrs vrs-ocr; do [[ -x $CONDA/envs/$e/bin/python ]] || "$CONDA/bin/conda" create -y -q -n "$e" python=3.11 pip; done
"$CONDA/envs/vrs/bin/python" -m pip install -q -r requirements/run.txt
"$CONDA/envs/vrs-ocr/bin/python" -m pip install -q -r requirements/vrs-ocr.lock.txt --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/

echo "4 of 5  Models"
fetch() {   # address, file, checksum
  if [[ -f $2 ]] && echo "$3  $2" | sha256sum -c --status; then return; fi
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 5 --speed-limit 1000 --speed-time 60 -C - -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --status || { rm -f "$2.part"; stop "$2 did not download properly. Run this again."; }
  mv "$2.part" "$2"
}
HF=https://huggingface.co/timm
fetch $HF/vit_base_patch16_clip_224.openai/resolve/977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d/open_clip_model.safetensors models/pretrained/clip/open_clip_model.safetensors 4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f
fetch $HF/vit_base_patch14_dinov2.lvd142m/resolve/4685c99dabffe5affac90bd99dbffd25801ae58d/model.safetensors models/pretrained/dinov2/model.safetensors 55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b
# The first use of the number reader downloads its models
"$CONDA/envs/vrs-ocr/bin/python" -c "from src.anpr.paddle_reader import PaddleReader; PaddleReader()" >/dev/null 2>&1 || stop "The number reader did not load. To see why: $CONDA/envs/vrs-ocr/bin/python -c 'from src.anpr.paddle_reader import PaddleReader; PaddleReader()'"
"$CONDA/envs/vrs/bin/python" -c "import torch; assert torch.cuda.is_available()" || stop "PyTorch cannot use the graphics card. Update the NVIDIA driver."

echo "5 of 5  Database"
scripts/setup.sh
command -v google-chrome google-chrome-stable chromium chromium-browser >/dev/null || echo "Note: without Google Chrome, reports are made in Word but not PDF."
echo; echo "Installed. Start it with: scripts/start.sh"
