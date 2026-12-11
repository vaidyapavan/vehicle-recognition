"""Evaluate trained plate detectors. Run in `vrs`.

    python -I scripts/eval_plate.py yolo11s yolo11m          # validation: compare models, choose thresholds
    python -I scripts/eval_plate.py yolo11s --test           # test: final score, after the choice is made

The threshold is chosen on validation and saved, and the test run only reads it. Writes to data/processed/plate_eval/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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

from src.dataprep.npds import read_manifest  # noqa: E402
from src.detection import evaluate as ev  # noqa: E402
from src.detection.conditions import CONDITIONS  # noqa: E402
from src.detection.plate_detector import SIZE, fit_to_canvas  # noqa: E402
from src.dataprep.report import montage  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/plate_detector.yaml").read_text())
DATA = ROOT / "data/processed/npds_yolo"
OUT = ROOT / "data/processed/plate_eval"


def load(split: str) -> list[dict]:
    rows = [r for r in read_manifest(DATA) if r["split"] == split]
    for r in rows:
        r["img"] = cv2.imread(str(DATA / "images" / split / r["image"]))
        h, w = r["img"].shape[:2]
        lab = [list(map(float, ln.split()[1:])) for ln in
               (DATA / "labels" / split / f"{Path(r['image']).stem}.txt").read_text().splitlines()]
        r["truth"] = np.array([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
                               for x, y, bw, bh in lab]).reshape(-1, 4)
    return rows


def predict(model: YOLO, rows: list[dict], change=lambda x: x, batch: int = 32, **kw) -> list[ev.ImageResult]:
    """Detect plates exactly as production does, with the same grey margin."""
    out = []
    kw = kw or {"quantize": 16}
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        fits = [fit_to_canvas(change(r["img"])) for r in chunk]
        preds = model.predict([c for c, _ in fits], conf=0.001, iou=0.7, imgsz=SIZE, device=0, max_det=300,
                              verbose=False, **kw)
        for r, (_, fit), p in zip(chunk, fits, preds):
            h, w = r["img"].shape[:2]
            out.append(ev.ImageResult(r["image"], r["group"], r["truth"], fit.to_image(p.boxes.xyxy.cpu().numpy(), w, h),
                                      p.boxes.conf.cpu().numpy()))
    return out


def with_interval(results, stat) -> dict:
    lo, hi = ev.interval(results, stat)
    return {"value": round(stat(results), 4), "low": round(lo, 4), "high": round(hi, 4)}


def subset(rows, results, keep) -> list[ev.ImageResult]:
    return [x for r, x in zip(rows, results) if keep(r)]


def plate_size_table(results, conf) -> dict:
    """Recall by plate width in a 640-pixel image."""
    table = {}
    for name, lo, hi in (("under 64 px", 0, 64), ("64 to 127 px", 64, 128), ("128 px and over", 128, 1e9)):
        n = hit = 0
        for r in results:
            found, _ = ev.match(r, conf)
            w = r.truth[:, 2] - r.truth[:, 0] if len(r.truth) else np.array([])
            sel = (w >= lo) & (w < hi)
            n, hit = n + int(sel.sum()), hit + int(found[sel].sum()) if len(sel) else hit
        table[name] = {"plates": n, "recall": round(hit / n, 4) if n else None}
    return table


def plots(model: YOLO, split: str, name: str) -> None:
    """Confusion matrix and curves drawn by Ultralytics, saved to plate_eval/<name>_<split>/."""
    model.val(data=str(DATA / "data.yaml"), split=split, imgsz=640, batch=32, device=0, quantize=16, plots=True, verbose=False,
              project=str(OUT), name=f"{name}_{split}", exist_ok=True)


def failures(rows, results, conf, path: Path, n: int = 20) -> int:
    """Montage of images with a missed plate (green = truth, red = detection)."""
    tiles = []
    for r, x in zip(rows, results):
        found, wrong = ev.match(x, conf)
        if found.all() and not wrong:
            continue
        img = r["img"].copy()
        for b in x.truth:
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 190, 0), 3)
        for b, c in zip(x.boxes, x.conf):
            if c >= conf:
                cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 2)
        tiles.append((img, f"{r['photo']} miss {int((~found).sum())} wrong {wrong}"))
    montage(tiles[:n], path)
    return len(tiles)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--runs", type=Path, default=ROOT / CFG["runs"])
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    OUT.mkdir(parents=True, exist_ok=True)
    thresholds_file = OUT / "thresholds.json"
    thresholds = json.loads(thresholds_file.read_text()) if thresholds_file.exists() else {}
    split = "test" if a.test else "val"
    if a.test and (missing := [m for m in a.models if m not in thresholds]):
        print(f"STOP: no validation threshold for {missing}. Run without --test first.")
        return 1
    rows = load(split)

    for name in a.models:
        model = YOLO(a.runs / name / "weights/best.pt")
        results = predict(model, rows)
        if not a.test:
            thresholds[name] = ev.best_threshold(results)
            thresholds_file.write_text(json.dumps(thresholds, indent=2))
        conf = thresholds[name]
        s = ev.score(results, conf)
        plots(model, split, name)
        map50, map5095 = ev.average_precision(results)
        report = {
            "model": name, "split": split, "images": len(rows), "plates": s.plates, "threshold": conf,
            "mAP50": round(map50, 4), "mAP50-95": round(map5095, 4),
            "at_threshold": {
                "found": s.found, "missed": s.plates - s.found, "wrong": s.wrong,
                "recall": with_interval(results, lambda x: ev.score(x, conf).recall),
                "precision": with_interval(results, lambda x: ev.score(x, conf).precision),
                "main_plate_found": with_interval(results, lambda x: ev.main_plate_found(x, conf)),
            },
            "by_plate_width": plate_size_table(results, conf),
            "by_orientation": {o: round(ev.score(subset(rows, results, lambda r: r["orientation"] == o), conf).recall, 4)
                               for o in sorted({r["orientation"] for r in rows})},
            "conditions": {},
        }
        for cname, fn in CONDITIONS.items():
            cr = predict(model, rows, fn)
            cs = ev.score(cr, conf)
            report["conditions"][cname] = {"recall": round(cs.recall, 4), "precision": round(cs.precision, 4),
                                           "main_plate_found": round(ev.main_plate_found(cr, conf), 4)}
        grey = predict(model, rows, lambda x: cv2.cvtColor(cv2.cvtColor(CONDITIONS["colour"](x), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR))
        cs = ev.score(grey, conf)
        report["conditions"]["colour, turned grey first"] = {"recall": round(cs.recall, 4), "precision": round(cs.precision, 4),
                                                             "main_plate_found": round(ev.main_plate_found(grey, conf), 4)}
        report["images_with_an_error"] = failures(rows, results, conf, OUT / f"errors_{name}_{split}.jpg")
        (OUT / f"{name}_{split}.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
