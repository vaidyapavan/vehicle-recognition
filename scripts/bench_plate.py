"""Speed of the plate detector on this GPU: PyTorch FP32, PyTorch FP16 and TensorRT FP16. Run in `vrs`.

    python -I scripts/bench_plate.py yolo11s yolo11m

One 1920x1080 frame at a time, prepared as in production. Also checks on validation that a faster format did not lose
accuracy. Run it when nothing else of ours is on the GPU. Writes data/processed/plate_eval/speed.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLBACKEND"] = "Agg"  # never use a display: it is the laptop's, and goes away when that disconnects
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from scripts.eval_plate import load, predict  # noqa: E402
from src.detection import evaluate as ev  # noqa: E402
from src.detection.plate_detector import SIZE, fit_to_canvas  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/plate_detector.yaml").read_text())
DATA = ROOT / "data/processed/npds_yolo"
OUT = ROOT / "data/processed/plate_eval"


def frames(n: int = 100) -> list[np.ndarray]:
    """Validation photos scaled into 1080p frames."""
    out = []
    for p in sorted((DATA / "images/val").iterdir())[:n]:
        f = np.zeros((1080, 1920, 3), np.uint8)
        f[:, 420:1500] = cv2.resize(cv2.imread(str(p)), (1080, 1080))
        out.append(f)
    return out


def timing(model: YOLO, imgs: list[np.ndarray], **kw) -> dict:
    def detect(f):
        canvas, fit = fit_to_canvas(f)
        r = model.predict(canvas, imgsz=SIZE, conf=0.25, device=0, verbose=False, **kw)[0]
        fit.to_image(r.boxes.xyxy.cpu().numpy(), f.shape[1], f.shape[0])
        return r.speed["inference"]

    for f in imgs[:50]:
        detect(f)
    wall, net = [], []
    for _ in range(5):
        for f in imgs:
            t = time.perf_counter()
            net.append(detect(f))
            wall.append((time.perf_counter() - t) * 1000)
    return {"total_ms_p50": round(float(np.percentile(wall, 50)), 1), "total_ms_p95": round(float(np.percentile(wall, 95)), 1),
            "network_ms_p50": round(float(np.percentile(net, 50)), 1)}


def accuracy(model: YOLO, rows: list[dict], engine: bool, **kw) -> dict:
    # The engine takes one image at a time, and its precision is fixed inside it.
    results = predict(model, rows, batch=1 if engine else 32, **(kw or {"quantize": None}))
    m50, m5095 = ev.average_precision(results)
    return {"val_mAP50": round(m50, 4), "val_mAP50-95": round(m5095, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--runs", type=Path, default=ROOT / CFG["runs"])
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    OUT.mkdir(parents=True, exist_ok=True)
    imgs, rows, table = frames(), load("val"), {}
    for name in a.models:
        pt = a.runs / name / "weights/best.pt"
        engine = pt.with_suffix(".engine")
        if not engine.exists():
            print(f"{name}: no TensorRT engine. Run scripts/export_plate.py first, in vrs-export", flush=True)
        for label, path, kw in (("PyTorch FP32", pt, {"quantize": 32}), ("PyTorch FP16", pt, {"quantize": 16}),
                                ("TensorRT FP16", engine, {})):
            if not path.exists():
                continue
            m = YOLO(path, task="detect")
            row = {**timing(m, imgs, **kw), **accuracy(m, rows, path == engine, **kw), "file_mb": round(path.stat().st_size / 2**20, 1)}
            table[f"{name} {label}"] = row
            print(f"{name} {label}: {row}", flush=True)
            del m
            torch.cuda.empty_cache()
    table["gpu_load_from_other_jobs"] = os.popen(
        "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader").read().strip()
    (OUT / "speed.json").write_text(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
