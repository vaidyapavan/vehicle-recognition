"""Simulated weighbridge conditions for stress-testing a detector. Deterministic, and never used in training."""
from __future__ import annotations

import cv2
import numpy as np


def _rng(img: np.ndarray) -> np.random.Generator:
    return np.random.default_rng(int(img[::17, ::17].sum()) % 2**32)


def _gain(img, g):
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def night(img):
    dark = _gain(img, 0.25).astype(np.float32)
    return np.clip(dark + _rng(img).normal(0, 9, img.shape), 0, 255).astype(np.uint8)


def glare(img):
    h, w = img.shape[:2]
    y, x = np.mgrid[:h, :w]
    spot = np.exp(-(((x - w * 0.5) / (w * 0.35)) ** 2 + ((y - h * 0.35) / (h * 0.35)) ** 2))
    return np.clip(img + 150 * spot[..., None], 0, 255).astype(np.uint8)


def motion(img, length: int = 13):
    k = np.zeros((length, length), np.float32)
    k[length // 2] = 1 / length
    return cv2.filter2D(img, -1, k)


def out_of_focus(img):
    return cv2.GaussianBlur(img, (0, 0), 3)


def rain(img):
    rng, out = _rng(img), _gain(img, 0.8)
    layer = np.zeros_like(out)
    for x, y in rng.integers(0, [img.shape[1], img.shape[0]], (700, 2)):
        cv2.line(layer, (int(x), int(y)), (int(x) + 3, int(y) + 16), (190, 190, 190), 1)
    return cv2.addWeighted(out, 1.0, cv2.blur(layer, (2, 2)), 0.6, 0)


def fog(img):
    return np.clip(img * 0.4 + 200 * 0.6, 0, 255).astype(np.uint8)


def low_resolution(img):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (w // 3, h // 3), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)


def colour(img):
    """Patchy colour on a grey photo, to check that the detector does not depend on grey input."""
    rng = _rng(img)
    hue = cv2.resize(rng.integers(0, 180, (6, 6), dtype=np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(cv2.merge([hue, np.full_like(hue, 110), grey]), cv2.COLOR_HSV2BGR)


CONDITIONS = {"as is": lambda x: x, "night": night, "glare": glare, "motion blur": motion, "out of focus": out_of_focus,
              "rain": rain, "fog": fog, "low resolution": low_resolution, "colour": colour}
