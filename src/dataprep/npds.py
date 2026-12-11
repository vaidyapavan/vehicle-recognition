"""NPDS dataset preparation: read the Roboflow COCO export, group copies, split without leakage, write YOLO.

Nothing here tunes or trains. All functions are deterministic for a given seed.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import stat
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
MAX_UNPACKED_BYTES = 40 * 2**30
MIN_BOX_PX = 2.0

Box = tuple[float, float, float, float]  # x, y, width, height in pixels, top-left origin


# ---------------------------------------------------------------- extraction

def safe_extract(archive: Path, dest: Path) -> int:
    """Extract a zip into a new directory. Refuses path escapes, links and oversized archives."""
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if sum(m.file_size for m in members) > MAX_UNPACKED_BYTES:
            raise ValueError(f"{archive.name} unpacks to more than {MAX_UNPACKED_BYTES // 2**30} GB")
        root = dest.resolve()
        for m in members:
            if not (dest / m.filename).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in {archive.name}: {m.filename!r}")
            if stat.S_ISLNK(m.external_attr >> 16):
                raise ValueError(f"link in {archive.name}: {m.filename!r}")
        dest.mkdir(parents=True, exist_ok=True)
        for m in members:
            zf.extract(m, dest)
    return len(members)


# ---------------------------------------------------------------- grouping

_RF_RE = re.compile(r"^(?P<stem>.+)\.rf\.[0-9A-Za-z_-]+$")
_EXT_RE = re.compile(r"_(?:jpe?g|png|webp|bmp|tiff?|gif|avif|jfif)$", re.I)
_VIDEO_RE = re.compile(r"^(?P<video>.+_(?:mp4|avi|mov|mkv|webm))-\d+$", re.I)


def group_key(file_name: str) -> str:
    """Source identity of a Roboflow file: all augmented copies of one photo, and all frames of one
    video, share a key. `car1_jpg.rf.3f2a.jpg` -> `car1`, `clip_mp4-12_jpg.rf.9b.jpg` -> `clip_mp4`."""
    stem = Path(file_name).stem
    if m := _RF_RE.match(stem):
        stem = m["stem"]
    stem = _EXT_RE.sub("", stem)
    if m := _VIDEO_RE.match(stem):
        stem = m["video"]
    return stem.lower()


class UnionFind:
    """Merges groups that turn out to hold the same photo."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self._parent.setdefault(x, x)
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Smaller name wins, so the result does not depend on call order.
            self._parent[max(ra, rb)] = min(ra, rb)


def split_groups(sizes: Mapping[str, int], seed: int = 42, ratios: Mapping[str, float] = RATIOS,
                 train_only: Iterable[str] = ()) -> dict[str, str]:
    """Assign whole groups to splits so the counts land near `ratios`. Groups in `train_only` go to train."""
    out = {g: "train" for g in train_only}
    order = sorted(g for g in sizes if g not in out)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -sizes[g])  # stable: largest first keeps the final counts close
    total = sum(sizes.values())
    filled: Counter[str] = Counter(train=sum(sizes[g] for g in out))
    for g in order:
        split = max(ratios, key=lambda s: (ratios[s] * total - filled[s]) / ratios[s])
        out[g] = split
        filled[split] += sizes[g]
    return out


# ---------------------------------------------------------------- reading COCO

@dataclass
class Record:
    """One image with its plate boxes."""

    path: Path
    width: int
    height: int
    key: str
    boxes: list[Box] = field(default_factory=list)


@dataclass
class Inventory:
    """Everything found in the raw export."""

    records: list[Record]
    json_files: list[Path]
    class_counts: Counter[str]   # annotations per class name
    missing: list[str]           # listed in the JSON but not on disk
    unlisted: int                # on disk but not in any JSON


def _is_coco(data: object) -> bool:
    return isinstance(data, dict) and {"images", "annotations", "categories"} <= data.keys()


def load_export(root: Path) -> Inventory:
    """Read every COCO JSON under `root`. All original splits are pooled, because we re-split."""
    root = root.resolve()
    records: list[Record] = []
    json_files: list[Path] = []
    classes: Counter[str] = Counter()
    missing: list[str] = []
    for jf in sorted(root.rglob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not _is_coco(data):
            continue
        json_files.append(jf)
        names = {c["id"]: c["name"] for c in data["categories"]}
        by_image: dict[int, list[dict]] = defaultdict(list)
        for a in data["annotations"]:
            by_image[a["image_id"]].append(a)
            classes[names.get(a["category_id"], f"id{a['category_id']}")] += 1
        for im in data["images"]:
            path = (jf.parent / im["file_name"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                missing.append(im["file_name"])
                continue
            records.append(Record(
                path=path, width=int(im["width"]), height=int(im["height"]),
                key=group_key(path.name),
                boxes=[tuple(float(v) for v in a["bbox"]) for a in by_image[im["id"]]],
            ))
    if not json_files:
        raise FileNotFoundError(f"no COCO annotation JSON under {root}")
    listed = {r.path for r in records}
    if len(listed) != len(records):
        raise ValueError("the same image is listed more than once across the annotation files")
    on_disk = {p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    return Inventory(records, json_files, classes, missing, len(on_disk - listed))


# ---------------------------------------------------------------- boxes

def _iou(a: Box, b: Box) -> float:
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def clean_boxes(boxes: Iterable[Box], width: int, height: int) -> tuple[list[Box], Counter[str]]:
    """Clip to the image, then drop degenerate and duplicate boxes. Returns the boxes and what changed."""
    kept: list[Box] = []
    changes: Counter[str] = Counter()
    for x, y, w, h in boxes:
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(width), x + w), min(float(height), y + h)
        if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
            changes["dropped_degenerate"] += 1
            continue
        box = (x0, y0, x1 - x0, y1 - y0)
        if max(abs(x0 - x), abs(y0 - y), abs(x1 - x - w), abs(y1 - y - h)) > 0.5:
            changes["clipped"] += 1
        if any(_iou(box, k) > 0.95 for k in kept):
            changes["dropped_duplicate"] += 1
            continue
        kept.append(box)
    return kept, changes


def yolo_lines(boxes: Sequence[Box], width: int, height: int) -> list[str]:
    """COCO pixel boxes to single-class YOLO label lines."""
    return [f"0 {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}"
            for x, y, w, h in boxes]


# ---------------------------------------------------------------- writing and checking YOLO

MANIFEST_FIELDS = ["split", "group", "photo", "image", "source", "orientation", "width", "height", "boxes"]


@dataclass
class Item:
    """One image chosen for the dataset."""

    record: Record
    split: str
    group: str         # photos of one vehicle
    orientation: str   # upright, mirrored or unverified


def write_yolo(items: Sequence[Item], out: Path, raw_root: Path) -> Counter[str]:
    """Write the YOLO dataset at `out`. Images are hard-linked, so they take no extra space.

    Builds in a temporary folder and renames at the end, so a crash never leaves a half dataset.
    """
    if out.exists():
        raise FileExistsError(f"{out} exists. Remove it or pass --force")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for s in SPLITS:
        (tmp / "images" / s).mkdir(parents=True)
        (tmp / "labels" / s).mkdir(parents=True)
    changes: Counter[str] = Counter()
    rows = []
    for it in sorted(items, key=lambda it: it.record.path):
        r, split = it.record, it.split
        boxes, ch = clean_boxes(r.boxes, r.width, r.height)
        changes.update(ch)
        dst = tmp / "images" / split / r.path.name
        if dst.exists():
            raise ValueError(f"two source images share the name {r.path.name}")
        try:
            os.link(r.path, dst)
        except OSError:
            shutil.copy2(r.path, dst)
        lines = yolo_lines(boxes, r.width, r.height)
        (tmp / "labels" / split / f"{r.path.stem}.txt").write_text("".join(f"{ln}\n" for ln in lines))
        rows.append([split, it.group, r.key, dst.name, r.path.relative_to(raw_root.resolve()), it.orientation,
                     r.width, r.height, len(boxes)])
    with (tmp / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(MANIFEST_FIELDS)
        w.writerows(rows)
    # Absolute path: Ultralytics resolves a relative one against its own datasets folder.
    (tmp / "data.yaml").write_text(
        f"path: {out.resolve()}\n" + "".join(f"{s}: images/{s}\n" for s in SPLITS) + "names:\n  0: plate\n")
    tmp.rename(out)
    return changes


def read_manifest(out: Path) -> list[dict[str, str]]:
    with (out / "manifest.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def verify_yolo(out: Path) -> list[str]:
    """Check the dataset on disk from scratch. Returns problems, empty if it is clean."""
    problems: list[str] = []
    rows = read_manifest(out)
    splits_of_group: dict[str, set[str]] = defaultdict(set)
    splits_of_key: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        splits_of_group[r["group"]].add(r["split"])
        splits_of_key[group_key(r["image"])].add(r["split"])
    for what, table in (("vehicle group", splits_of_group), ("photo", splits_of_key)):
        for name, s in table.items():
            if len(s) > 1:
                problems.append(f"LEAK: {what} {name!r} is in {sorted(s)}")
    for s in ("val", "test"):
        copies = Counter(r["photo"] for r in rows if r["split"] == s)
        if extra := [k for k, n in copies.items() if n > 1]:
            problems.append(f"{s}: {len(extra)} photos have more than one copy")
        if bad := [r["image"] for r in rows if r["split"] == s and r["orientation"] == "mirrored"]:
            problems.append(f"{s}: {len(bad)} mirrored images")
    listed = Counter(r["split"] for r in rows)
    for s in SPLITS:
        images = {p.stem for p in (out / "images" / s).iterdir()}
        labels = {p.stem for p in (out / "labels" / s).iterdir()}
        if images != labels:
            problems.append(f"{s}: {len(images ^ labels)} images and labels do not pair up")
        if len(images) != listed[s]:
            problems.append(f"{s}: {len(images)} images on disk, {listed[s]} in the manifest")
        if not images:
            problems.append(f"{s}: empty")
        for lf in (out / "labels" / s).iterdir():
            for ln in lf.read_text().splitlines():
                parts = ln.split()
                try:
                    cls, vals = parts[0], [float(v) for v in parts[1:]]
                except (IndexError, ValueError):
                    problems.append(f"{lf.name}: unreadable line {ln!r}")
                    continue
                ok = cls == "0" and len(vals) == 4 and all(0 <= v <= 1 for v in vals) and min(vals[2:]) > 0
                if not ok:
                    problems.append(f"{lf.name}: bad line {ln!r}")
    return problems
