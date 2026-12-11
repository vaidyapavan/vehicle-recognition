"""Prepare plates for labelling: cut them out and fill in what ANPR reads. Run in `vrs`.

    python -I scripts/prefill_labels.py test                        # plates of the dataset's test photos
    python -I scripts/prefill_labels.py site1 --images some/folder  # any other photos; plates found by the detector

Writes data/processed/labelling/<name>/. Labels already there are kept. Then run scripts/label_plates.py <name>.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.anpr.labels import Task, write_tasks  # noqa: E402
from src.anpr.pipeline import Anpr  # noqa: E402
from src.anpr.preprocess import READINGS, cut  # noqa: E402
from src.anpr.tags import suggest  # noqa: E402

NPDS, PLATES = ROOT / "data/processed/npds_yolo", ROOT / "data/processed/plates/index.csv"


def from_dataset(split: str):
    with PLATES.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:
                note = "This photo may be mirrored." if r["orientation"] == "unverified" else ""
                yield r["id"], NPDS / "images" / split / r["image"], [float(r[k]) for k in ("x1", "y1", "x2", "y2")], r["group"], note


def from_folder(folder: Path, anpr: Anpr):
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")):
        img = cv2.imread(str(path))
        if img is None:
            print(f"cannot open {path}")
            continue
        stem = re.sub(r"[^A-Za-z0-9_-]", "_", str(path.relative_to(folder).with_suffix("")))
        for i, (box, _) in enumerate(anpr.detector(img)):
            yield f"{stem}_{i}", path, box, "", ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--images", type=Path)
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        ap.error("the name may contain letters, digits, - and _")
    if not args.images and args.name not in ("val", "test"):
        ap.error("--images is needed unless the name is val or test")
    out = ROOT / "data/processed/labelling" / args.name
    (out / "crops").mkdir(parents=True, exist_ok=True)
    tasks = []
    with Anpr.from_config() as anpr:
        for pid, path, box, group, note in (from_folder(args.images.resolve(), anpr) if args.images else from_dataset(args.name)):
            photo = cv2.imread(str(path))
            crop = cut(photo, box)
            verdict = anpr.read_crops([crop])[0]
            lines = anpr.reader.read([READINGS["medium"](crop)])[0]
            cv2.imwrite(str(out / "crops" / f"{pid}.png"), crop)
            shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            tasks.append(Task(pid, f"{pid}.png", str(shown), " ".join(f"{v:.0f}" for v in box), group, verdict.text,
                              f"{verdict.confidence:.3f}", ";".join(suggest(photo, crop, lines)), note))
    write_tasks(out, tasks)
    print(f"{len(tasks)} plates ready in {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
