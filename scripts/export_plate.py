"""Export trained plate detectors to TensorRT FP16. Run in `vrs-export`.

    ~/miniforge3/envs/vrs-export/bin/python -I scripts/export_plate.py yolo11s yolo11m
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLBACKEND"] = "Agg"  # never use a display: it is the laptop's, and goes away when that disconnects
os.chdir(ROOT)

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs/plate")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    for name in a.models:
        pt = a.runs / name / "weights/best.pt"
        engine = pt.with_suffix(".engine")
        if engine.exists() and engine.stat().st_mtime > pt.stat().st_mtime:
            print(f"{name}: already exported")
            continue
        YOLO(pt).export(format="engine", quantize=16, imgsz=640, device=0, workspace=4)
        print(f"{name}: exported to {engine}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
