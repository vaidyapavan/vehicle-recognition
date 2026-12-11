"""Plate numbers checked by a person, kept as CSV. One folder per set of photos, under data/processed/labelling/.

queue.csv   what to label, written by scripts/prefill_labels.py
labels.csv  the answers, written by scripts/label_plates.py
"""
from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

STATUSES = ("ok", "unreadable", "turned", "cut off", "not a plate")   # turned = mirrored or sideways
TAGS = ("dark", "blurred", "tilted", "two lines")


@dataclass
class Task:
    """One plate to label."""

    id: str
    crop: str               # file name inside the set's crops/ folder
    photo: str              # path from the project root
    box: str                # x1 y1 x2 y2 in the photo
    group: str = ""         # plates of one vehicle share a group
    prefill: str = ""
    confidence: str = "0"
    tags: str = ""          # suggested, separated by ;
    note: str = ""          # shown to the person labelling


@dataclass
class Label:
    """One answer. `text` is empty unless status is "ok"."""

    id: str
    status: str
    text: str = ""
    tags: str = ""
    labelled_by: str = ""
    updated: str = ""


def _read(path: Path, cls):
    if not path.exists():
        return []
    names = {f.name for f in fields(cls)}
    with path.open(newline="") as f:
        return [cls(**{k: v for k, v in row.items() if k in names}) for row in csv.DictReader(f)]


def _write(path: Path, rows, cls) -> None:
    """Replace the file in one step, so that a crash cannot leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, [f.name for f in fields(cls)])
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_tasks(folder: Path) -> list[Task]:
    return _read(folder / "queue.csv", Task)


def write_tasks(folder: Path, tasks: list[Task]) -> None:
    _write(folder / "queue.csv", tasks, Task)


def read_labels(folder: Path, name: str = "labels.csv") -> dict[str, Label]:
    return {x.id: x for x in _read(folder / name, Label)}


def write_labels(folder: Path, labels: dict[str, Label], name: str = "labels.csv") -> None:
    _write(folder / name, list(labels.values()), Label)
