"""Read every plate in NPDS, in all 8 orientations. Run in `vrs-ocr`. Safe to stop and run again.

    nohup ~/miniforge3/envs/vrs-ocr/bin/python -I scripts/read_plates.py > logs/phase1_read_plates.log 2>&1 &

Writes data/processed/plate_readings.csv, which is used to keep photos of one vehicle in one split and to find
turned images. It changes nothing in the dataset.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.dataprep import npds  # noqa: E402
from src.dataprep import orientation as ori  # noqa: E402
from src.dataprep.paddle_engine import make_ocr  # noqa: E402

FIELDS = ["image", "part", "box", "defect", "decided_by", "text", "confidence", "box_w", "box_h"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/npds")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/plate_readings.csv")
    ap.add_argument("--min-side", type=float, default=14, help="skip plates with a shorter side than this, in pixels")
    a = ap.parse_args()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if a.out.exists():
        text = a.out.read_text()
        whole = text[:text.rfind("\n") + 1]  # an interrupted run can leave half a line
        rows = list(csv.DictReader(whole.splitlines()))
        # The last image may be missing some of its plates, so read it again.
        last = rows[-1]["image"] if rows else ""
        rows = [r for r in rows if r["image"] != last]
        done = {r["image"] for r in rows}
        with a.out.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
    else:
        with a.out.open("w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    todo = [r for r in sorted(npds.load_export(a.raw).records, key=lambda r: r.path) if r.path.name not in done]
    print(f"{len(done):,} images already read, {len(todo):,} to go", flush=True)
    ocr, start = make_ocr(), time.time()
    with a.out.open("a", newline="") as f:
        w = csv.writer(f)
        for n, r in enumerate(todo, 1):
            img = cv2.imread(str(r.path))
            boxes, _ = npds.clean_boxes(r.boxes, r.width, r.height)
            rows = []
            for i, b in enumerate(boxes):
                if min(b[2:]) < a.min_side:
                    v = ori.Verdict("too small", "", "", 0.0)
                else:
                    v = ori.classify(ori.prepare_crop(img, b), ocr)
                rows.append([r.path.name, r.path.parent.name, i, v.defect, v.how, v.text, f"{v.conf:.3f}", f"{b[2]:.0f}", f"{b[3]:.0f}"])
            w.writerows(rows or [[r.path.name, r.path.parent.name, -1, "no plate", "", "", "0", "0", "0"]])
            if n % 200 == 0:
                f.flush()
                rate = n / (time.time() - start)
                print(f"{n:,}/{len(todo):,}  {rate:.1f} images/s  {(len(todo) - n) / rate / 60:.0f} min left", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
