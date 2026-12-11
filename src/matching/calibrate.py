"""Learn which differences between two photos matter.

A general image model also reacts to light, background and angle. From photos of the same vehicle we learn which directions
of its vectors those change, and play them down; from photos of different vehicles, which directions tell vehicles apart.
This is linear discriminant analysis. Fit it again on photos from the site once there are some.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Calibration:
    mean: np.ndarray
    project: np.ndarray         # vector length x kept directions
    slope: float = 1.0          # similarity to probability of the same vehicle
    offset: float = 0.0
    model: str = "dinov2"

    def vectors(self, raw: np.ndarray) -> np.ndarray:
        y = (np.asarray(raw, np.float64) - self.mean) @ self.project
        return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)

    def probability(self, similarity):
        return 1 / (1 + np.exp(-(self.slope * np.asarray(similarity) + self.offset)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean.astype(np.float32), project=self.project.astype(np.float32), slope=self.slope,
                            offset=self.offset, model=self.model)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        with np.load(path) as d:
            return cls(d["mean"], d["project"], float(d["slope"]), float(d["offset"]), str(d["model"]))


def fit(raw: np.ndarray, same: Sequence, keep: int = 128, shrink: float = 1.0) -> Calibration:
    """`same[i]` names what photo i shows. Rows with the same name must look the same to the system."""
    x = np.asarray(raw, np.float64)
    names: dict = {}
    for i, k in enumerate(same):
        names.setdefault(k, []).append(i)
    centres = np.stack([x[v].mean(0) for v in names.values()])
    spread = [x[v] - x[v].mean(0) for v in names.values() if len(v) > 1]
    if not spread or len(names) < 3:
        raise ValueError("needs several vehicles, some of them with more than one photo")
    within = np.concatenate(spread)
    cov = within.T @ within / len(within)
    cov += shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
    val, vec = np.linalg.eigh(cov)
    white = vec / np.sqrt(val)
    mean = centres.mean(0)
    _, _, vt = np.linalg.svd((centres - mean) @ white, full_matrices=False)
    return Calibration(mean, white @ vt[:keep].T)


def fit_probability(pos: np.ndarray, neg: np.ndarray, steps: int = 200) -> tuple[float, float]:
    """Logistic curve from similarity to probability, with the same weight for both kinds of pair. Returns slope, offset."""
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    w = np.concatenate([np.full(len(pos), .5 / len(pos)), np.full(len(neg), .5 / len(neg))])
    a = np.stack([s, np.ones_like(s)], 1)
    b = np.zeros(2)
    for _ in range(steps):          # Newton's method, with a little regularisation
        p = 1 / (1 + np.exp(-np.clip(a @ b, -30, 30)))
        g = a.T @ (w * (p - y)) + 1e-6 * b
        h = (a * (w * p * (1 - p))[:, None]).T @ a + 1e-6 * np.eye(2)
        step = np.linalg.solve(h, g)
        b -= step
        if np.abs(step).max() < 1e-9:
            break
    return float(b[0]), float(b[1])
