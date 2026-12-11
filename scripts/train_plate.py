"""Train the plate detector. Run in `vrs`. Long, so use nohup:

    setsid nohup ~/miniforge3/envs/vrs/bin/python -I scripts/train_plate.py yolo11s yolo11m > logs/phase2_train.log 2>&1 &

To stop it, stop the workers too, or they keep the GPU memory:  pkill -u $USER -f scripts/train_plate.py

Never looks at the test split. Finished models are skipped, and an interrupted one resumes.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLBACKEND"] = "Agg"  # never use a display: it is the laptop's, and goes away when that disconnects
os.chdir(ROOT)

import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from src.detection.augment import plate_augmentations  # noqa: E402


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs/plate_detector.yaml").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", choices=sorted(cfg["models"]))
    ap.add_argument("--epochs", type=int, default=None, help="for a quick trial")
    ap.add_argument("--runs", type=Path, default=ROOT / cfg["runs"])
    a = ap.parse_args()

    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory free: {free / 2**30:.1f} of {total / 2**30:.1f} GB", flush=True)
    need = cfg["gpu_memory_gb"] + cfg["reserve_gb"]
    if free < need * 2**30:
        print(f"STOP: training needs {cfg['gpu_memory_gb']} GB and must leave {cfg['reserve_gb']} GB for others.")
        return 1
    torch.cuda.set_per_process_memory_fraction(min(1.0, cfg["gpu_memory_gb"] * 2**30 / total))

    for name in a.models:
        run = a.runs / name
        if (run / "DONE").exists():
            print(f"{name}: already trained", flush=True)
            continue
        last = run / "weights/last.pt"
        if last.exists():
            print(f"{name}: resuming", flush=True)
            YOLO(last).train(resume=True)
        else:
            m = cfg["models"][name]
            args = dict(cfg["train"])
            if a.epochs:
                args["epochs"] = a.epochs
            YOLO(ROOT / "models/pretrained" / m["weights"]).train(
                data=str(ROOT / cfg["data"]), batch=m["batch"], device=0, project=str(a.runs), name=name, exist_ok=True,
                augmentations=plate_augmentations(), **args)
        (run / "DONE").touch()
        print(f"{name}: finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
