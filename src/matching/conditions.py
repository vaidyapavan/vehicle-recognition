"""Changes between two weighings, simulated: light, weather, camera, and the load. Deterministic."""
from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from src.detection import conditions as base

Box = tuple[float, float, float, float]


def _rng(img: np.ndarray) -> np.random.Generator:
    return np.random.default_rng(int(img[::13, ::13].sum()) % 2**32)


def dusk(img: np.ndarray, box: Box) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)


def harsh_sun(img: np.ndarray, box: Box) -> np.ndarray:
    """Strong contrast, with a shadow falling across half the vehicle."""
    out = np.clip((img.astype(np.float32) - 110) * 1.5 + 140, 0, 255)
    x1, _, x2, _ = box
    out[:, int((x1 + x2) / 2):] *= 0.5
    return out.astype(np.uint8)


def moved_camera(img: np.ndarray, box: Box) -> np.ndarray:
    """The vehicle stops a little to one side, seen from slightly further round."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    d = 0.09
    dst = np.float32([[w * d, h * d * .6], [w * .98, 0], [w, h], [w * d * .4, h * (1 - d * .4)]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)


def blocked(img: np.ndarray, box: Box) -> np.ndarray:
    """A pole and a person stand in front."""
    out, (x1, y1, x2, y2) = img.copy(), map(int, box)
    w = x2 - x1
    side = x1 + int(w * 0.18)
    out[y1:y2, side:side + max(2, int(w * .05))] = 90
    px = x1 + int(w * 0.75)
    out[y1 + (y2 - y1) // 3:y2, px:px + max(2, int(w * .14))] = 60
    return out


def load_changed(img: np.ndarray, box: Box) -> np.ndarray:
    """The top third of the vehicle, where the load shows, looks quite different."""
    out, rng, (x1, y1, x2, y2) = img.copy(), _rng(img), map(int, box)
    y3 = y1 + (y2 - y1) * 35 // 100
    if y3 > y1 and x2 > x1:
        noise = cv2.resize(rng.integers(60, 200, (7, 9, 1), dtype=np.uint8), (x2 - x1, y3 - y1), interpolation=cv2.INTER_CUBIC)
        out[y1:y3, x1:x2] = noise[..., None] if noise.ndim == 2 else noise
    return out


def _plain(fn) -> Callable[[np.ndarray, Box], np.ndarray]:
    return lambda img, box: fn(img)


CONDITIONS: dict[str, Callable[[np.ndarray, Box], np.ndarray]] = {
    "same light": lambda img, box: img,
    "dusk": dusk,
    "night": _plain(base.night),
    "harsh sun": harsh_sun,
    "glare": _plain(base.glare),
    "rain": _plain(base.rain),
    "fog": _plain(base.fog),
    "motion blur": _plain(base.motion),
    "out of focus": _plain(base.out_of_focus),
    "moved camera": moved_camera,
    "partly blocked": blocked,
    "load changed": load_changed,
}
