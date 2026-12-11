"""Prepare a plate crop for OCR: cut with a margin, enlarge, lift contrast, straighten."""
from __future__ import annotations

import math

import cv2
import numpy as np


def cut(img: np.ndarray, box, pad: float = 0.12) -> np.ndarray:
    """Cut x1, y1, x2, y2 out of the image with a margin, stopping at the image edge."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    mx, my = (x2 - x1) * pad, (y2 - y1) * pad
    xa, ya = max(0, int(x1 - mx)), max(0, int(y1 - my))
    xb, yb = min(w, math.ceil(x2 + mx)), min(h, math.ceil(y2 + my))
    return img[ya:max(yb, ya + 1), xa:max(xb, xa + 1)].copy()


def enlarge(img: np.ndarray, short_side: int = 96, max_scale: float = 8.0) -> np.ndarray:
    """Scale up small crops. Large ones are left alone."""
    s = min(max_scale, short_side / max(1, min(img.shape[:2])))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else img


def margin(img: np.ndarray, px: int = 16) -> np.ndarray:
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_REPLICATE)


def contrast(img: np.ndarray) -> np.ndarray:
    """CLAHE on brightness only."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def straighten(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Make a slanted text area level and square. `quad` is 4 corners: top-left, top-right, bottom-right, bottom-left.

    The whole crop is warped, not just the text area, so a second line of the plate is kept.
    """
    tl, tr, br, bl = np.asarray(quad, dtype=np.float32)
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    if w < 4 or h < 4:
        return img
    m = cv2.getAffineTransform(np.float32([tl, tr, bl]), np.float32([[0, 0], [w, 0], [0, h]]))
    ih, iw = img.shape[:2]
    corners = cv2.transform(np.float32([[[0, 0], [iw, 0], [iw, ih], [0, ih]]]), m)[0]
    lo, hi = corners.min(0), corners.max(0)
    size = np.ceil(hi - lo).astype(int)
    if (size > 4 * max(ih, iw)).any():
        return img
    m[:, 2] -= lo
    return cv2.warpAffine(img, m, (int(size[0]), int(size[1])), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# The readings taken of every plate. Chosen on the validation plates: different sizes make different mistakes, and the
# contrast version helps at night. Straightening is not among them, because PaddleOCR levels each text line itself.
READINGS = {
    "small": lambda c: margin(enlarge(c, 64), 10),
    "medium": lambda c: margin(enlarge(c, 96), 16),
    "large": lambda c: margin(enlarge(c, 256), 32),
    "contrast": lambda c: margin(contrast(enlarge(c, 96)), 16),
}


def readings(crop: np.ndarray) -> list[np.ndarray]:
    """The versions of a plate crop to send to OCR."""
    return [prepare(crop) for prepare in READINGS.values()]
