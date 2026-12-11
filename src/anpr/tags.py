"""Guess the conditions a plate was photographed in. A person can correct the guess while labelling."""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from src.anpr.lines import TextLine, rows, slope, text_width
from src.anpr.plate_format import normalise
from src.anpr.reading import IGNORABLE

DARK = 80           # mean brightness of the photo, 0 to 255
BLURRED = 0.012     # see sharpness(); picked on the validation plates
TILTED = 10         # degrees


def sharpness(crop: np.ndarray) -> float:
    """Edge strength at a standard size and contrast, so that plates of different sizes compare."""
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    s = 96 / grey.shape[0]
    grey = cv2.resize(grey, (max(1, round(grey.shape[1] * s)), 96), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    g = grey[12:-12].astype(np.float32)
    g = (g - g.mean()) / (np.percentile(g, 95) - np.percentile(g, 5) + 1)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def suggest(photo: np.ndarray, crop: np.ndarray, lines: Sequence[TextLine]) -> list[str]:
    """Tags for a plate. `lines` is what OCR found on it."""
    tags = []
    if photo.mean() < DARK:
        tags.append("dark")
    if sharpness(crop) < BLURRED:
        tags.append("blurred")
    lines = [ln for ln in lines if len(normalise(ln.text)) >= 3 and normalise(ln.text) not in IGNORABLE]
    if lines and abs(slope(max(lines, key=lambda ln: text_width(ln.quad)).quad)) > TILTED:
        tags.append("tilted")
    two = len(rows(lines)) > 1 if lines else crop.shape[1] / crop.shape[0] < 2.2
    return tags + ["two lines"] * two
