"""Accuracy of telling vehicles apart."""
from __future__ import annotations

import numpy as np


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Chance that a same-vehicle pair scores above a different-vehicle pair."""
    s = np.concatenate([pos, neg])
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, count = np.unique(s, return_inverse=True, return_counts=True)     # tied scores share a rank
    ranks = (np.bincount(inv, ranks) / count)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def eer(pos: np.ndarray, neg: np.ndarray) -> float:
    """Error rate at the threshold where false accepts and false rejects are equally common."""
    t = np.unique(np.concatenate([pos, neg]))
    far = 1 - np.searchsorted(np.sort(neg), t, side="left") / len(neg)
    frr = np.searchsorted(np.sort(pos), t, side="left") / len(pos)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def accept_rate(pos: np.ndarray, neg: np.ndarray, far: float) -> float:
    """Share of same-vehicle pairs accepted when this share of different-vehicle pairs is wrongly accepted."""
    return float((pos > np.quantile(neg, 1 - far)).mean())
