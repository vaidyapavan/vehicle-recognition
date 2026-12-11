"""Accuracy of plate reading."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reading:
    """What was read on one plate against what is printed on it."""

    truth: str
    text: str               # empty if the plate was not found or not read
    valid: bool
    trusted: bool
    group: str = ""
    tags: tuple[str, ...] = ()


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def exact(rs: Sequence[Reading]) -> float:
    """Share of plates read without a single mistake."""
    return sum(r.text == r.truth for r in rs) / max(1, len(rs))


def characters(rs: Sequence[Reading]) -> float:
    """1 minus the character error rate."""
    return 1 - sum(edit_distance(r.truth, r.text) for r in rs) / max(1, sum(len(r.truth) for r in rs))


def interval(rs: Sequence[Reading], stat: Callable[[Sequence[Reading]], float], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval. Resamples vehicles rather than plates, because photos of one vehicle tend to go right together."""
    groups: dict[str, list[Reading]] = {}
    for i, r in enumerate(rs):
        groups.setdefault(r.group or f"#{i}", []).append(r)
    if not groups:
        return 0.0, 0.0
    members, rng = list(groups.values()), np.random.default_rng(seed)
    got = [stat([r for k in rng.integers(0, len(members), len(members)) for r in members[k]]) for _ in range(n)]
    return float(np.percentile(got, 2.5)), float(np.percentile(got, 97.5))


def summary(rs: Sequence[Reading]) -> dict:
    """All the headline numbers."""
    trusted = [r for r in rs if r.trusted]
    lo, hi = interval(rs, exact)
    return {
        "plates": len(rs),
        "exact": round(exact(rs), 4),
        "exact_95": [round(lo, 4), round(hi, 4)],
        "characters": round(characters(rs), 4),
        "valid_format": round(sum(r.valid for r in rs) / max(1, len(rs)), 4),
        "trusted": len(trusted),
        "trusted_wrong": sum(r.text != r.truth for r in trusted),
    }
