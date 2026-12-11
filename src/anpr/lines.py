"""Text lines found on a plate, and how to put them in reading order. No OCR engine is imported here."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.anpr.plate_format import normalise


@dataclass(frozen=True)
class TextLine:
    """One line of text. `quad` holds four corners in pixels of the image that was read, in any order."""

    text: str
    conf: float
    quad: tuple[tuple[float, float], ...]


def ordered_quad(quad) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left.

    The engine may start the corner list anywhere, so the order is worked out from the positions. The long sides are
    taken to run along the text, which holds for plates tilted by less than 45 degrees.
    """
    p = np.asarray(quad, dtype=np.float32)
    c = p - p.mean(0)
    p = p[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]      # clockwise on screen
    start = int(np.argmin(p.sum(1)))
    return np.roll(p, -start, axis=0)


def slope(quad) -> float:
    """Angle of the text in degrees, positive when it runs downhill to the right."""
    tl, tr, br, bl = ordered_quad(quad)
    dx, dy = (tr - tl) + (br - bl)
    return math.degrees(math.atan2(dy, dx))


def text_height(quad) -> float:
    tl, tr, br, bl = ordered_quad(quad)
    return float(np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2


def text_width(quad) -> float:
    tl, tr, br, bl = ordered_quad(quad)
    return float(np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2


def rows(lines: Sequence[TextLine]) -> list[list[TextLine]]:
    """Group lines into rows, top to bottom, each row left to right. Copes with a tilted plate."""
    lines = [ln for ln in lines if normalise(ln.text)]
    if not lines:
        return []
    # Measure positions along and across the direction of the widest line.
    angle = math.radians(slope(max(lines, key=lambda ln: text_width(ln.quad)).quad))
    cos, sin = math.cos(angle), math.sin(angle)
    placed = []
    for ln in lines:
        cx, cy = np.asarray(ln.quad, dtype=np.float32).mean(0)
        placed.append((cy * cos - cx * sin, cx * cos + cy * sin, text_height(ln.quad), ln))
    placed.sort(key=lambda t: t[0])
    out: list[list[tuple]] = []
    for item in placed:
        if out and item[0] - np.mean([t[0] for t in out[-1]]) < 0.5 * max(t[2] for t in (*out[-1], item)):
            out[-1].append(item)
        else:
            out.append([item])
    return [[t[3] for t in sorted(row, key=lambda t: t[1])] for row in out]


def join(lines: Sequence[TextLine]) -> tuple[str, float]:
    """Text in reading order and its confidence, weighted by the number of characters."""
    parts = [ln for row in rows(lines) for ln in row]
    weights = [len(normalise(ln.text)) for ln in parts]
    if not sum(weights):
        return "", 0.0
    return (" ".join(ln.text for ln in parts),
            sum(ln.conf * w for ln, w in zip(parts, weights)) / sum(weights))
