"""The parts of a photo that are compared: the whole vehicle, and its front around the number plate."""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[float, float, float, float]

# Plates are 500 x 120 mm in one line and 340 x 200 mm in two, so the plate gives the scale of the photo.
ONE_LINE_MM, TWO_LINE_MM, TWO_LINE_ASPECT = 500, 340, 2.2
FRONT_WIDTH_MM, FRONT_ABOVE_MM, FRONT_BELOW_MM = 2600, 2300, 500
# Without a plate there is no scale: the top of a goods vehicle is where the load changes, so leave it out.
NO_PLATE_TOP = 0.30


def _cut(img: np.ndarray, box: Box) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1 = max(0, min(w - 1, round(box[0]))), max(0, min(h - 1, round(box[1])))
    x2, y2 = max(x1 + 1, min(w, round(box[2]))), max(y1 + 1, min(h, round(box[3])))
    return img[y1:y2, x1:x2]


def hide_plate(img: np.ndarray, plate: Box | None) -> np.ndarray:
    """Smear the number out, so that appearance is judged separately from the number."""
    if plate is None:
        return img
    out = img.copy()
    mx, my = 0.05 * (plate[2] - plate[0]), 0.08 * (plate[3] - plate[1])
    part = _cut(out, (plate[0] - mx, plate[1] - my, plate[2] + mx, plate[3] + my))
    part[:] = np.median(part.reshape(-1, part.shape[2]), axis=0)
    return out


def front_box(vehicle: Box, plate: Box | None) -> Box:
    """The part of the vehicle around its plate: cab, grille, lights. Always inside the vehicle's box."""
    x1, y1, x2, y2 = vehicle
    if plate is None:
        return x1, y1 + NO_PLATE_TOP * (y2 - y1), x2, y2
    w, h = plate[2] - plate[0], max(1e-6, plate[3] - plate[1])
    px = w / (TWO_LINE_MM if w / h < TWO_LINE_ASPECT else ONE_LINE_MM)        # pixels per millimetre
    cx = (plate[0] + plate[2]) / 2
    box = (max(x1, cx - FRONT_WIDTH_MM / 2 * px), max(y1, plate[1] - FRONT_ABOVE_MM * px),
           min(x2, cx + FRONT_WIDTH_MM / 2 * px), min(y2, plate[3] + FRONT_BELOW_MM * px))
    return box if box[2] - box[0] > 8 and box[3] - box[1] > 8 else vehicle


def crops(img: np.ndarray, vehicle: Box, plate: Box | None) -> dict[str, np.ndarray]:
    """The pictures to compare, with the number hidden."""
    hidden = hide_plate(img, plate)
    return {"whole": _cut(hidden, vehicle), "front": _cut(hidden, front_box(vehicle, plate))}


def square(img: np.ndarray, size: int) -> np.ndarray:
    """Pad to a square with grey and scale, so that the vehicle keeps its shape."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((size, size, 3), 114, np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out
