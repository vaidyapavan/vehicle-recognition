"""Turn OCR lines into one plate number, and settle between several readings of the same plate."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from src.anpr.lines import TextLine, rows, text_height
from src.anpr.plate_format import correct_plate, normalise

MAX_LINES = 7           # more lines than this: keep the tallest
LINE_COST = 1.0         # for leaving a line out, plus this much per character in it:
CHAR_COST = 0.25
IGNORABLE = {"IND", "ND", "IN", "INO", "1ND", "IIND"}


@dataclass(frozen=True)
class Candidate:
    """One reading of a plate."""

    text: str = ""
    valid: bool = False
    conf: float = 0.0       # the OCR engine's own confidence, weighted by characters
    cost: float = 0.0       # how far the reading was bent to fit the format
    raw: str = ""           # everything the engine read, untouched

    @property
    def weight(self) -> float:
        return self.conf * math.exp(-0.4 * self.cost) if self.valid else 0.0


def _joined(parts: Sequence[TextLine]) -> tuple[str, float]:
    n = [len(normalise(ln.text)) for ln in parts]
    return " ".join(ln.text for ln in parts), sum(ln.conf * k for ln, k in zip(parts, n)) / max(1, sum(n))


def read_plate(lines: Sequence[TextLine]) -> Candidate:
    """Best plate number in the lines. Lines that do not belong, such as a maker's name, may be left out."""
    parts = [ln for row in rows(lines) for ln in row]
    if not parts:
        return Candidate()
    raw, conf = _joined(parts)
    if len(parts) > MAX_LINES:
        tallest = sorted(parts, key=lambda ln: -text_height(ln.quad))[:MAX_LINES]
        parts = [ln for ln in parts if ln in tallest]
    best: Candidate | None = None
    for k in range(len(parts), 0, -1):
        for chosen in combinations(range(len(parts)), k):
            left_out = sum(LINE_COST + CHAR_COST * len(normalise(parts[i].text)) for i in range(len(parts))
                           if i not in chosen and normalise(parts[i].text) not in IGNORABLE)
            text, c = _joined([parts[i] for i in chosen])
            plate = correct_plate(text)
            if plate.valid:
                cand = Candidate(plate.text, True, c, plate.cost + left_out, raw)
                if best is None or cand.cost < best.cost:
                    best = cand
    return best or Candidate(normalise(raw), False, conf, 0.0, raw)


@dataclass(frozen=True)
class Verdict:
    """The number settled on for a plate."""

    text: str
    valid: bool
    confidence: float       # 0 to 1: share of the readings behind this number, scaled by how sure they were
    raw: str


def settle(candidates: Sequence[Candidate]) -> Verdict:
    """Vote between readings of one plate. A valid number always beats an invalid one."""
    votes: dict[str, float] = defaultdict(float)
    for c in candidates:
        if c.valid:
            votes[c.text] += c.weight
    if votes:
        text = max(votes, key=lambda t: votes[t])
        best = max((c for c in candidates if c.text == text), key=lambda c: c.weight)
        return Verdict(text, True, min(1.0, votes[text] / len(candidates)), best.raw)
    best = max(candidates, key=lambda c: (c.conf * min(1, len(c.text) / 8)), default=Candidate())
    return Verdict(best.text, False, best.conf / 2, best.raw)
