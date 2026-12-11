"""Score plate reading against labelled plates. Run in `vrs`.

    python -I scripts/eval_anpr.py test                       # labels made by a person
    python -I scripts/eval_anpr.py test --labels claude.csv   # provisional labels

"End to end" runs the detector on the whole photo, so a plate it misses counts as wrong. "Reading only" is given the
true box. Writes data/processed/labelling/<name>/score_<labels>.json and mistakes_<labels>.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.anpr import evaluate as ev  # noqa: E402
from src.anpr.labels import TAGS, read_labels, read_tasks  # noqa: E402
from src.anpr.pipeline import Anpr, PlateResult  # noqa: E402
from src.anpr.preprocess import cut  # noqa: E402


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def match(plates: list[PlateResult], box) -> PlateResult | None:
    best = max(plates, key=lambda p: iou(p.box, box), default=None)
    return best if best and iou(best.box, box) >= 0.5 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--also-unsure", action="store_true", help="count plates whose label is a guess")
    args = ap.parse_args()
    folder = ROOT / "data/processed/labelling" / args.name
    labels, tasks = read_labels(folder, args.labels), read_tasks(folder)
    wanted = ("ok", "unsure") if args.also_unsure else ("ok",)
    chosen = [t for t in tasks if t.id in labels and labels[t.id].status in wanted]
    if not chosen:
        ap.error(f"no readable plates labelled in {folder / args.labels}")

    end, only, mistakes, times, results = [], [], [], [], {}
    with Anpr.from_config() as anpr:
        for t in chosen:
            truth, tags = labels[t.id].text, tuple((labels[t.id].tags or t.tags).split(";"))
            box = [float(v) for v in t.box.split()]
            img = cv2.imread(str(ROOT / t.photo))
            if t.photo not in results:
                start = time.perf_counter()
                results[t.photo] = anpr(img).plates
                times.append(time.perf_counter() - start)
            found = match(results[t.photo], box)
            end.append(ev.Reading(truth, found.text if found else "", bool(found and found.is_valid_format),
                                  bool(found and found.trusted), t.group, tags + (() if found else ("missed",))))
            v = anpr.read_crops([cut(img, box)])[0]
            only.append(ev.Reading(truth, v.text, v.valid, v.valid and v.confidence >= anpr.trust_at, t.group, tags))
            if end[-1].text != truth:
                mistakes.append([t.id, truth, end[-1].text, end[-1].valid, end[-1].trusted,
                                 "not found" if not found else found.raw_text, only[-1].text, ";".join(tags)])

    small = {t.id for t in chosen if float(t.box.split()[2]) - float(t.box.split()[0]) < 64}
    report = {
        "labels": args.labels,
        "end_to_end": ev.summary(end),
        "not_found": sum("missed" in r.tags for r in end),
        "reading_only": ev.summary(only),
        "by_condition": {tag: ev.summary([r for r in end if tag in r.tags]) for tag in TAGS},
        "no_condition": ev.summary([r for r in end if not set(TAGS) & set(r.tags)]),
        "one_line": ev.summary([r for r in end if "two lines" not in r.tags]),
        "under_64_px": ev.summary([r for t, r in zip(chosen, end) if t.id in small]),
        "ms_per_photo": {"median": round(1000 * float(np.median(times))), "p95": round(1000 * float(np.percentile(times, 95)))},
    }
    name = Path(args.labels).stem + ("_unsure" if args.also_unsure else "")
    (folder / f"score_{name}.json").write_text(json.dumps(report, indent=2))
    with (folder / f"mistakes_{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "truth", "read", "valid", "trusted", "ocr", "reading_only", "tags"])
        w.writerows(mistakes)
    for k, v in report.items():
        print(f"{k}: {json.dumps(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
