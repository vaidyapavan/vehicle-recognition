"""Prepare NPDS for YOLO training. Run in the `vrs` environment.

    python -I scripts/prepare_npds.py extract    # unzip data/raw/npds/*.zip
    python -I scripts/prepare_npds.py inspect    # structure, classes, counts
    python -I scripts/prepare_npds.py build      # leakage-safe split, YOLO dataset, report

`build` needs the output of scripts/read_plates.py and scripts/find_turned.py.

`-I` keeps Python from importing anything that may sit next to the downloaded files.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataprep import npds  # noqa: E402


def cmd_extract(a: argparse.Namespace) -> int:
    archives = sorted(a.raw.glob("*.zip"))
    if not archives:
        print(f"No zip in {a.raw}. Download it from https://data.mendeley.com/datasets/sxrnr7hwtk/1")
        return 1
    base = a.raw / "extracted"
    for z in archives:
        dest = base / z.stem
        if dest.exists():
            print(f"{z.name}: already extracted")
            continue
        print(f"{z.name}: {npds.safe_extract(z, dest):,} files")
    # Mendeley often wraps the real export in an outer zip.
    for z in sorted(p for p in base.rglob("*.zip")):
        dest = z.with_suffix("")
        if not dest.exists():
            print(f"nested {z.name}: {npds.safe_extract(z, dest):,} files")
    for other in sorted(p for e in ("*.rar", "*.7z", "*.tar*") for p in a.raw.rglob(e)):
        print(f"WARNING: {other.name} is not a zip and was not extracted")
    return 0


def cmd_inspect(a: argparse.Namespace) -> int:
    inv = npds.load_export(a.raw)
    copies = Counter(Counter(r.key for r in inv.records).values())
    info = {
        "annotation_files": [str(p.relative_to(a.raw.resolve())) for p in inv.json_files],
        "images": len(inv.records),
        "images_missing_on_disk": len(inv.missing),
        "images_on_disk_without_annotations": inv.unlisted,
        "source_photos": len({r.key for r in inv.records}),
        "copies_per_photo": {str(k): v for k, v in sorted(copies.items())},
        "annotations_per_class": dict(inv.class_counts),
        "images_with_no_plate": sum(not r.boxes for r in inv.records),
        "image_sizes": {f"{w}x{h}": n for (w, h), n in
                        Counter((r.width, r.height) for r in inv.records).most_common(5)},
        "example_names": [r.path.name for r in inv.records[:5]],
    }
    print(json.dumps(info, indent=2))
    a.processed.mkdir(parents=True, exist_ok=True)
    (a.processed / "npds_inspect.json").write_text(json.dumps(info, indent=2))
    return 0


def cmd_build(a: argparse.Namespace) -> int:
    from src.dataprep import neardup, report, selection

    inv = npds.load_export(a.raw)
    used = [c for c, n in inv.class_counts.items() if n]
    if len(used) > 1 and not a.merge_classes:
        print(f"STOP: the annotations use several classes: {dict(inv.class_counts)}. "
              "If they are all plates, pass --merge-classes.")
        return 1

    print(f"Fingerprinting {len(inv.records):,} images")
    prints = neardup.fingerprint_all([r.path for r in inv.records], a.workers)
    corrupt = [r.path.name for r, p in zip(inv.records, prints) if not p.ok]
    wrong_size = [r.path.name for r, p in zip(inv.records, prints) if p.ok and (p.width, p.height) != (r.width, r.height)]
    if wrong_size:
        print(f"STOP: {len(wrong_size)} images differ in size from the annotations, e.g. {wrong_size[:3]}")
        return 1
    ok = [(r, p) for r, p in zip(inv.records, prints) if p.ok]
    records = [r for r, _ in ok]

    ev = selection.load_evidence(a.turns, a.readings)
    unread = [r.path.name for r in records if r.path.name not in ev]
    if unread:
        print(f"STOP: {len(unread):,} images are missing from {a.turns.name} or {a.readings.name}. "
              "Run scripts/find_turned.py and scripts/read_plates.py to the end first.")
        return 1

    by_photo: dict[str, list[npds.Record]] = defaultdict(list)
    for r in records:
        by_photo[r.key].append(r)
    usable = {k: [r for r in v if ev[r.path.name].right_way_up] for k, v in by_photo.items()}
    lost = sorted(k for k, v in usable.items() if not v)

    # Groups: photos of one vehicle, and one photo under two names.
    uf = npds.UnionFind()
    look_alike = 0
    for i, j in neardup.near_duplicates([p for _, p in ok]):
        look_alike += uf.find(records[i].key) != uf.find(records[j].key)
        uf.union(records[i].key, records[j].key)
    linked = selection.link_vehicles(uf, {k: [p for r in v for p in ev[r.path.name].plates] for k, v in by_photo.items()})
    group_of = {k: uf.find(k) for k in by_photo}
    sizes = Counter(group_of[k] for k in by_photo if usable[k])
    biggest = max(sizes.values())
    if biggest > a.max_group * len(by_photo):
        print(f"STOP: the largest vehicle group holds {biggest:,} of {len(by_photo):,} photos. The grouping is too loose.")
        return 1

    eval_copy = {k: selection.pick_eval_copy(v, ev) for k, v in usable.items()}
    has_eval = {group_of[k] for k, c in eval_copy.items() if c}
    split_of = npds.split_groups(sizes, seed=a.seed, train_only=sorted(set(sizes) - has_eval))

    items: list[npds.Item] = []
    no_copy = 0
    for k, copies in usable.items():
        if not copies:
            continue
        g = group_of[k]
        if split_of[g] == "train":
            items += [npds.Item(r, "train", g, ev[r.path.name].mirror) for r in copies]
        elif c := eval_copy[k]:
            items.append(npds.Item(c[0], split_of[g], g, c[1]))
        else:
            no_copy += 1

    if a.force:
        shutil.rmtree(a.out, ignore_errors=True)
    changes = npds.write_yolo(items, a.out, a.raw)
    problems = npds.verify_yolo(a.out)
    for p in problems[:20]:
        print("PROBLEM:", p)

    turned = sum(not ev[r.path.name].right_way_up for r in records)
    unverified = Counter(i.split for i in items if i.orientation == selection.UNVERIFIED)
    notes = [
        f"Sideways and upside-down images removed: {turned:,} of {len(records):,}. "
        f"Photos lost because every copy was turned: {len(lost):,} of {len(by_photo):,}.",
        f"Photos of a vehicle that also appears in another photo: {linked:,}. Look-alike photos joined: {look_alike:,}. "
        f"Vehicle groups: {len(sizes):,}. Largest: {biggest:,} photos.",
        f"Validation and test use one copy per photo. Copies whose plate could not be read, so they may be mirrored: "
        f"{unverified['val']:,} in val, {unverified['test']:,} in test. They are kept, because dropping them would leave "
        f"only easy plates. Photos dropped from val and test because every copy is mirrored: {no_copy:,}.",
        f"Unreadable images skipped: {len(corrupt):,}. Listed but missing on disk: {len(inv.missing):,}. "
        f"On disk without annotations: {inv.unlisted:,}.",
        f"Boxes clipped to the image: {changes['clipped']:,}. Too small and dropped: {changes['dropped_degenerate']:,}. "
        f"Duplicates dropped: {changes['dropped_duplicate']:,}.",
        f"Classes merged into `plate`: {', '.join(used)}.",
        f"Split seed {a.seed}. Leakage and label check: {'PASS' if not problems else f'{len(problems)} PROBLEMS'}.",
    ]
    path = report.write_report(a.out, npds.read_manifest(a.out), a.processed / "dataset_report", notes)
    print("\n".join(notes))
    print(f"Report: {path}")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["extract", "inspect", "build"])
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/npds")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=None, help="YOLO dataset folder")
    ap.add_argument("--readings", type=Path, default=None, help="output of scripts/read_plates.py")
    ap.add_argument("--turns", type=Path, default=None, help="output of scripts/find_turned.py")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-group", type=float, default=0.02, help="largest share of the photos one vehicle may have")
    ap.add_argument("--merge-classes", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing YOLO dataset")
    a = ap.parse_args()
    a.out = a.out or a.processed / "npds_yolo"
    a.readings = a.readings or a.processed / "plate_readings.csv"
    a.turns = a.turns or a.processed / "turn_scores.csv"
    return {"extract": cmd_extract, "inspect": cmd_inspect, "build": cmd_build}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
