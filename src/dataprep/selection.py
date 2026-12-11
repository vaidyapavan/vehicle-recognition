"""Decide which images to use, and which photos show the same vehicle.

Decision of 2026-12-10 ("option 1"): sideways and upside-down images are removed. Training keeps upright and mirrored
images. Validation and test use one upright copy of each photo.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.dataprep.npds import Record, UnionFind

SURE, LIKELY = 0.8, 0.5
UPRIGHT, MIRRORED, UNVERIFIED = "upright", "mirrored", "unverified"


@dataclass(frozen=True)
class Plate:
    """One plate reading from scripts/read_plates.py."""

    defect: str
    decided_by: str
    text: str
    conf: float

    @property
    def certain(self) -> bool:
        return self.decided_by == "format"


@dataclass
class Evidence:
    """What is known about one image."""

    p_flat: float                     # classifier probability that the image is the right way up
    plates: list[Plate] = field(default_factory=list)

    @property
    def _flips(self) -> Counter[str]:
        return Counter(p.defect for p in self.plates if p.certain)

    @property
    def right_way_up(self) -> bool:
        if self.p_flat >= SURE:
            return True
        flat = self._flips[UPRIGHT] + self._flips[MIRRORED]
        return self.p_flat >= LIKELY and flat > sum(self._flips.values()) - flat

    @property
    def mirror(self) -> str:
        """`unverified` when no plate could be read, so nobody can tell from the text."""
        up, mi = self._flips[UPRIGHT], self._flips[MIRRORED]
        return UPRIGHT if up > mi else MIRRORED if mi > up else UNVERIFIED


def load_evidence(turns: Path, readings: Path) -> dict[str, Evidence]:
    with turns.open(newline="") as f:
        out = {r["image"]: Evidence(float(r["p0"])) for r in csv.DictReader(f)}
    with readings.open(newline="") as f:
        seen = set()
        for r in csv.DictReader(f):
            seen.add(r["image"])
            if r["image"] in out:
                out[r["image"]].plates.append(Plate(r["defect"], r["decided_by"], r["text"], float(r["confidence"])))
    # An image whose plates were not read yet must not pass for one with unreadable plates.
    return {k: v for k, v in out.items() if k in seen}


# ---------------------------------------------------------------- same vehicle

def edit_distance_at_most(a: str, b: str, limit: int) -> bool:
    if abs(len(a) - len(b)) > limit:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return False
        prev = cur
    return prev[-1] <= limit


def _number(key: str) -> int | None:
    m = re.search(r"(\d+)(?!.*\d)", key)
    return int(m.group(1)) if m else None


# Photos this close in number were probably taken one after another. Keep these tight: NPDS has a depot full of buses
# with near-identical plates (GJ18Z9078, GJ18Z5098, ...), and looser values chain them all into one "vehicle".
NEAR, MAX_EDITS, MIN_TEXT, MIN_TEXT_CONF = 5, 1, 8, 0.8


def link_vehicles(uf: UnionFind, plates_of: Mapping[str, Iterable[Plate]]) -> int:
    """Join photos of one vehicle: the same plate anywhere, or almost the same plate in photos taken together, where
    the difference is probably a misread character. Returns the number of photos linked to another."""
    sure: dict[str, set[str]] = defaultdict(set)
    loose: list[tuple[int, str, str]] = []
    for key, plates in plates_of.items():
        for p in plates:
            if p.certain:
                sure[p.text].add(key)
            if len(p.text) >= MIN_TEXT and p.conf >= MIN_TEXT_CONF and (n := _number(key)) is not None:
                loose.append((n, key, p.text))
    linked: set[str] = set()

    def join(a: str, b: str) -> None:
        uf.union(a, b)
        linked.update((a, b))

    for keys in sure.values():
        first, *rest = sorted(keys)
        for k in rest:
            join(first, k)
    loose.sort()
    for i, (n, key, text) in enumerate(loose):
        for m, other, text2 in loose[i + 1:]:
            if m - n > NEAR:
                break
            if key != other and edit_distance_at_most(text, text2, MAX_EDITS):
                join(key, other)
    return len(linked)


# ---------------------------------------------------------------- one copy per photo

def pick_eval_copy(copies: Sequence[Record], ev: Mapping[str, Evidence]) -> tuple[Record, str] | None:
    """The best copy of a photo for validation or test, or None if there is no usable one.

    A copy with an unreadable plate is allowed and marked `unverified`. Dropping those would leave only easy plates in
    the test set and flatter the score. Copies known to be mirrored are not allowed.
    """
    best = None
    for r in copies:
        e = ev[r.path.name]
        if not e.right_way_up or e.mirror == MIRRORED or not r.boxes:
            continue
        # Prefer a confirmed upright copy, then one from the published valid or test part, which is altered less.
        rank = (e.mirror != UPRIGHT, r.path.parent.name == "train", -e.p_flat, r.path.name)
        if best is None or rank < best[0]:
            best = (rank, r, e.mirror)
    return (best[1], best[2]) if best else None
