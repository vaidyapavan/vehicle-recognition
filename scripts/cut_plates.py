"""Cut the plates out of the validation and test photos, for OCR trials and labelling. Run in `vrs`.

    python -I scripts/cut_plates.py

Uses the dataset's own boxes, so that detector misses are scored separately. Writes data/processed/plates/<split>/ and
index.csv. Crops are not enlarged or enhanced.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.anpr.preprocess import cut  # noqa: E402
from src.dataprep.npds import read_manifest  # noqa: E402

DATA, OUT = ROOT / "data/processed/npds_yolo", ROOT / "data/processed/plates"
FIELDS = ["id", "split", "photo", "group", "image", "orientation", "x1", "y1", "x2", "y2"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in read_manifest(DATA):
        if r["split"] == "train":
            continue
        (OUT / r["split"]).mkdir(exist_ok=True)
        img = cv2.imread(str(DATA / "images" / r["split"] / r["image"]))
        h, w = img.shape[:2]
        labels = (DATA / "labels" / r["split"] / f"{Path(r['image']).stem}.txt").read_text().splitlines()
        boxes = []
        for ln in labels:
            cx, cy, bw, bh = (float(v) for v in ln.split()[1:])
            boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))  # plate 0 is the largest
        for i, b in enumerate(boxes):
            pid = f"{r['photo']}_{i}"
            cv2.imwrite(str(OUT / r["split"] / f"{pid}.png"), cut(img, b))
            rows.append([pid, r["split"], r["photo"], r["group"], r["image"], r["orientation"], *(f"{v:.1f}" for v in b)])
    with (OUT / "index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"{len(rows)} plates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
