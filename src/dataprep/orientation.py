"""Estimate how a plate is turned or mirrored, by reading all 8 orientations and keeping the best.

The OCR engine is passed in as a function, so the decision logic can be tested without a GPU.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from src.anpr.plate_format import find_plate, normalise
from src.dataprep.neardup import dihedral

# Entry k names the defect that dihedral(img, k) repairs. dihedral mirrors first, then turns counter-clockwise.
DEFECTS = (
    "upright",
    "rotated 90 right",
    "upside down",
    "rotated 90 left",
    "mirrored",
    "mirrored + rotated 90 (a)",
    "mirrored + upside down",
    "mirrored + rotated 90 (b)",
)
UNKNOWN = "unknown"

# PaddleOCR can read some plates the wrong way up, but with less confidence (0.73 to 0.92 seen on NPDS).
MIN_FORMAT_CONF = 0.93
MIN_CONF, MIN_LEN, MIN_MARGIN = 0.75, 6, 0.15


@dataclass
class Line:
    """One text line from the OCR engine. `w` and `h` are the line's own box in pixels."""

    text: str
    conf: float
    x: float
    y: float
    w: float
    h: float


@dataclass
class Reading:
    text: str = ""
    conf: float = 0.0
    plate: str | None = None


@dataclass
class Verdict:
    defect: str
    how: str          # "format" = matched the Indian plate format, "confidence" = OCR confidence only
    text: str
    conf: float


OcrFn = Callable[[Sequence[np.ndarray]], list[list[Line]]]


def read_lines(lines: Sequence[Line]) -> Reading:
    """Join the lines top to bottom. Tall lines are ignored: the engine turns those by itself, which would
    make a sideways plate look upright."""
    kept = sorted((ln for ln in lines if ln.w >= ln.h and normalise(ln.text)), key=lambda ln: ln.y)
    rows: list[list[Line]] = []
    for ln in kept:
        if rows and ln.y - rows[-1][0].y < 0.6 * rows[-1][0].h:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    parts = [ln for row in rows for ln in sorted(row, key=lambda ln: ln.x)]
    text = normalise("".join(ln.text for ln in parts))
    if not text:
        return Reading()
    weight = [len(normalise(ln.text)) for ln in parts]
    conf = sum(ln.conf * w for ln, w in zip(parts, weight)) / sum(weight)
    return Reading(text, conf, find_plate(text))


def decide(readings: Sequence[Reading]) -> Verdict:
    """Pick the orientation from 8 readings. Says `unknown` rather than guess."""
    valid = [k for k, r in enumerate(readings) if r.plate and r.conf >= MIN_FORMAT_CONF]
    if valid:
        k = max(valid, key=lambda k: readings[k].conf)
        return Verdict(DEFECTS[k], "format", readings[k].plate or "", readings[k].conf)
    score = [r.conf * min(1.0, len(r.text) / 8) for r in readings]
    order = sorted(range(8), key=lambda k: -score[k])
    best = readings[order[0]]
    if best.conf >= MIN_CONF and len(best.text) >= MIN_LEN and score[order[0]] - score[order[1]] >= MIN_MARGIN:
        return Verdict(DEFECTS[order[0]], "confidence", best.text, best.conf)
    return Verdict(UNKNOWN, "", best.text, best.conf)


def prepare_crop(img: np.ndarray, box: tuple[float, float, float, float], pad: float = 0.12) -> np.ndarray:
    """Cut the plate out with a margin and enlarge small ones."""
    h, w = img.shape[:2]
    x, y, bw, bh = box
    mx, my = bw * pad, bh * pad
    crop = img[max(0, int(y - my)):min(h, math.ceil(y + bh + my)), max(0, int(x - mx)):min(w, math.ceil(x + bw + mx))]
    scale = max(1.0, 96 / max(1, min(crop.shape[:2])))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_REPLICATE)


def classify(crop: np.ndarray, ocr: OcrFn) -> Verdict:
    return decide([read_lines(lines) for lines in ocr([dihedral(crop, k) for k in range(8)])])
