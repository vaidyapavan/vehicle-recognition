"""Detection metrics at a fixed confidence threshold, with error margins.

Ultralytics reports mAP. These functions answer the questions an operator has: how many plates are missed, and how many
detections are wrong?
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class ImageResult:
    """One image. Boxes are x1, y1, x2, y2 in pixels."""

    name: str
    group: str            # photos of one vehicle, resampled together
    truth: np.ndarray     # (n, 4)
    boxes: np.ndarray     # (m, 4)
    conf: np.ndarray      # (m,)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(r: ImageResult, conf: float, iou: float = 0.5) -> tuple[np.ndarray, int]:
    """Which true plates were found, and how many detections were wrong. Most confident detections choose first."""
    keep = np.flatnonzero(r.conf >= conf)
    keep = keep[np.argsort(-r.conf[keep], kind="stable")]
    table = iou_matrix(r.boxes[keep], r.truth)
    found = np.zeros(len(r.truth), bool)
    wrong = 0
    for row in table:
        row = np.where(found, 0.0, row)
        if row.size and row.max() >= iou:
            found[int(row.argmax())] = True
        else:
            wrong += 1
    return found, wrong


@dataclass
class Score:
    plates: int
    found: int
    wrong: int

    @property
    def recall(self) -> float:
        return self.found / self.plates if self.plates else float("nan")

    @property
    def precision(self) -> float:
        n = self.found + self.wrong
        return self.found / n if n else float("nan")

    @property
    def f1(self) -> float:
        d = 2 * self.found + self.wrong + (self.plates - self.found)
        return 2 * self.found / d if d else float("nan")


def score(results: Sequence[ImageResult], conf: float, iou: float = 0.5) -> Score:
    plates = found = wrong = 0
    for r in results:
        f, w = match(r, conf, iou)
        plates, found, wrong = plates + len(f), found + int(f.sum()), wrong + w
    return Score(plates, found, wrong)


def best_threshold(results: Sequence[ImageResult], grid: Sequence[float] | None = None) -> float:
    """Confidence with the best F1. Call this on validation only. Ties go to the middle of the best stretch."""
    grid = np.round(np.arange(0.05, 0.91, 0.01), 2) if grid is None else np.asarray(grid)
    f1 = np.array([score(results, c).f1 for c in grid])
    best = np.flatnonzero(f1 >= np.nanmax(f1) - 1e-9)
    return float(grid[best[len(best) // 2]])


def main_plate_found(results: Sequence[ImageResult], conf: float) -> float:
    """Share of images whose largest plate was found. At a weighbridge that is the vehicle being weighed."""
    hits = []
    for r in results:
        if len(r.truth):
            area = (r.truth[:, 2] - r.truth[:, 0]) * (r.truth[:, 3] - r.truth[:, 1])
            hits.append(match(r, conf)[0][int(area.argmax())])
    return float(np.mean(hits)) if hits else float("nan")


def interval(results: Sequence[ImageResult], stat, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of `stat(results)` by resampling vehicles, because photos of one vehicle are not independent."""
    groups: dict[str, list[ImageResult]] = {}
    for r in results:
        groups.setdefault(r.group, []).append(r)
    pools = list(groups.values())
    rng = np.random.default_rng(seed)
    vals = [stat([r for i in rng.integers(0, len(pools), len(pools)) for r in pools[i]]) for _ in range(n)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def average_precision(results: Sequence[ImageResult]) -> tuple[float, float]:
    """mAP50 and mAP50-95. Needs results predicted with a very low confidence limit, such as 0.001."""
    from ultralytics.utils.metrics import ap_per_class

    levels = np.linspace(0.5, 0.95, 10)
    hits, confs, plates = [], [], 0
    for r in results:
        plates += len(r.truth)
        table = iou_matrix(r.boxes, r.truth)
        hit = np.zeros((len(r.boxes), len(levels)), bool)
        if len(r.truth):
            for k, level in enumerate(levels):
                used: set[int] = set()
                for b in np.argsort(-r.conf, kind="stable"):
                    t = int(table[b].argmax())
                    if table[b, t] >= level and t not in used:
                        used.add(t)
                        hit[b, k] = True
        hits.append(hit)
        confs.append(r.conf)
    conf = np.concatenate(confs)
    ap = ap_per_class(np.concatenate(hits), conf, np.zeros(len(conf)), np.zeros(plates), plot=False)[5]
    return float(ap[:, 0].mean()), float(ap.mean())
