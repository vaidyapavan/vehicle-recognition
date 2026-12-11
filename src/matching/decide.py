"""Same vehicle or not: weigh up the two number plates and how alike the vehicles look."""
from __future__ import annotations

from dataclasses import dataclass

SAME, DIFFERENT, REVIEW = "SAME", "DIFFERENT", "REVIEW"

# Characters OCR confuses. Two numbers that differ only by these count as half a character apart.
ALIKE = [set(g) for g in ("0ODQU", "1ILT", "8B", "5S", "2Z", "6G", "4A", "7T", "MN", "VY", "CG", "UJ", "EF", "PR", "KX")]


@dataclass(frozen=True)
class PlateReading:
    """A number read from a photo. `trusted` means confident enough to use without a person checking."""

    text: str = ""
    confidence: float = 0.0
    valid: bool = False
    trusted: bool = False


@dataclass(frozen=True)
class Thresholds:
    """Probabilities, from the matcher's validation."""

    same_at: float
    different_at: float


@dataclass(frozen=True)
class Decision:
    decision: str               # SAME, DIFFERENT or REVIEW
    confidence: float           # 0 to 1
    plate_similarity: float | None      # 1 = the same number. None if either could not be read
    visual_similarity: float | None     # probability that the vehicles are the same, from looks alone
    reason: str
    warning: str = ""
    fraud_alert: bool = False


def distance(a: str, b: str) -> float:
    """Edits needed to turn one number into the other. Look-alike characters cost half."""
    row = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], float(i)
        for j, cb in enumerate(b, 1):
            swap = 0.0 if ca == cb else 0.5 if any(ca in g and cb in g for g in ALIKE) else 1.0
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + swap)
    return row[-1]


def similarity(a: str, b: str) -> float:
    return 1 - distance(a, b) / max(len(a), len(b), 1)


def decide(first: PlateReading, second: PlateReading, visual: float | None, at: Thresholds) -> Decision:
    """`visual` is the probability of the same vehicle from looks alone, or None if no vehicle could be found."""
    both = bool(first.text and second.text)
    plate = round(similarity(first.text, second.text), 3) if both else None
    seen = None if visual is None else round(visual, 3)
    looks = visual if visual is not None else 0.5

    def out(decision: str, confidence: float, reason: str, warning: str = "", fraud: bool = False) -> Decision:
        return Decision(decision, round(min(max(confidence, 0.0), 1.0), 3), plate, seen, reason, warning, fraud)

    if first.trusted and second.trusted:
        sure = min(first.confidence, second.confidence)
        if first.text == second.text:
            # A plate moved to another vehicle would look just like this.
            warning = ("The number matches, but the vehicles look different. Check that the plate was not swapped."
                       if visual is not None and visual < at.different_at else "")
            return out(SAME, 0.8 * sure + 0.2 * looks, f"Both photos show {first.text}.", warning)
        d = distance(first.text, second.text)
        if d <= 1:
            return out(REVIEW, 0.5, f"The numbers differ by one character: {first.text} and {second.text}. This may be a misreading.")
        return out(DIFFERENT, 0.8 * sure + 0.2 * (1 - looks), f"The numbers are different: {first.text} and {second.text}.", fraud=True)

    unsure = "The number could not be read with confidence in " + (
        "either photo" if not first.trusted and not second.trusted else "the first photo" if not first.trusted else "the second photo")
    if visual is None:
        return out(REVIEW, 0.0, f"{unsure}, and no vehicle was found to compare.")
    if first.valid and second.valid:
        if first.text == second.text and visual >= at.different_at:
            return out(SAME, 0.5 * visual + 0.5 * max(first.confidence, second.confidence),
                       f"{unsure}, but both readings are {first.text} and the vehicles look alike.")
        if distance(first.text, second.text) > 2 and visual >= at.same_at:
            return out(REVIEW, 0.5, f"The vehicles look alike, but the numbers seem different: {first.text} and {second.text}.")
    if visual >= at.same_at:
        return out(SAME, visual, f"{unsure}, but the vehicles look the same.",
                   "Decided on looks alone. Two vehicles of the same model can look the same.")
    if visual <= at.different_at:
        # Not a fraud alert: an open bonnet or something in front of the vehicle can also make it look different.
        return out(DIFFERENT, 1 - visual, f"{unsure}, and the vehicles look different.")
    return out(REVIEW, 0.5, f"{unsure}, and looks alone are not clear enough.")
