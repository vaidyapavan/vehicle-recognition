"""Indian registration numbers: validation, and correction of look-alike characters by position.

A standard number is two state letters, one or two district digits, up to three series letters and four digits, such as
MH 12 AB 1234. A Bharat-series number is two year digits, BH, four digits and one or two letters, such as 22 BH 1234 AA.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Current codes plus retired ones still seen on the road (OR, UA, TS, DN).
STATE_CODES: frozenset[str] = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR "
    "PB PY RJ SK TG TN TR TS UA UK UP WB".split()
)

_STANDARD = r"[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}"
_BHARAT = r"[0-9]{2}BH[0-9]{4}[A-Z]{1,2}"
STANDARD_RE = re.compile(f"^{_STANDARD}$")
BHARAT_RE = re.compile(f"^{_BHARAT}$")
# Lookahead, so that overlapping candidates are all tried.
_SEARCH_RE = re.compile(f"(?=({_BHARAT}|{_STANDARD}))")


def normalise(text: str) -> str:
    """Uppercase and drop everything except A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_valid_plate(text: str) -> bool:
    """True if `text` is already normalised and is a well-formed Indian number with a real state code.

    Stricter than the pattern alone: districts count from 1, so GJ00AB1234 and GJ0AB1234 are not numbers.
    """
    if BHARAT_RE.match(text):
        return True
    if not STANDARD_RE.match(text) or text[:2] not in STATE_CODES:
        return False
    district = re.match(r"[0-9]+", text[2:-4])
    return bool(district and district.group().strip("0"))


def find_plate(text: str) -> str | None:
    """Return the longest valid number inside `text`, ignoring extras such as the 'IND' hologram mark."""
    norm = normalise(text)
    # The "IND" mark can land anywhere in the reading, even between the two lines of a plate. It cannot be part
    # of the number, because Indian series letters never include I.
    found = {m.group(1) for t in (norm, norm.replace("IND", "")) for m in _SEARCH_RE.finditer(t)}
    found = {t for t in found if is_valid_plate(t)}
    return max(found, key=lambda t: (len(t), t)) if found else None


# ---------------------------------------------------------------- correction

# Look-alikes: what a character may really be, and how surprising that is. Learnt from the validation plates.
TO_DIGIT = {"O": ("0", 1), "I": ("1", 1), "B": ("8", 1), "S": ("5", 1), "Z": ("2", 1), "G": ("6", 1),
            "D": ("0", 1), "Q": ("0", 1), "L": ("1", 1), "T": ("1", 2), "U": ("0", 2), "A": ("4", 2)}
# Series letters never include O or I. On an Indian plate D has square corners and reads correctly, so a zero in the
# series is a Q whose tail was missed (9 of 9 cases on the validation plates).
TO_SERIES = {"0": ("Q", 1), "O": ("Q", 1), "1": ("L", 2), "I": ("L", 2), "8": ("B", 1), "5": ("S", 1), "2": ("Z", 1),
             "6": ("G", 1), "4": ("A", 2), "7": ("T", 2)}
# State letters have several possibilities, because the list of real codes settles which is meant.
TO_STATE = {"0": "ODGQ", "1": "ILJT", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B",
            "O": "GD", "C": "G", "U": "J", "I": "J", "V": "Y", "H": "M", "N": "M", "B": "R", "P": "R"}
DROP_COST = 2       # per stray character removed from either end
MAX_COST = 4


@dataclass(frozen=True)
class Plate:
    """A plate number worked out from raw OCR text."""

    text: str
    valid: bool
    changes: int    # characters replaced
    dropped: int    # stray characters removed, not counting IND
    cost: float = 0     # how far the reading had to be bent to fit. 0 = read exactly as printed


def _layouts(n: int) -> list[str]:
    """Position patterns for a number of n characters. S = state, D = digit, L = series, B and H = themselves."""
    out = []
    for district in (2, 1):
        series = n - 6 - district
        if 0 <= series <= 3:
            out.append("SS" + "D" * district + "L" * series + "DDDD")
    for tail in (1, 2):
        if n == 8 + tail:
            out.append("DDBHDDDD" + "L" * tail)
    return out


def _state(pair: str) -> tuple[str, int] | None:
    """The real state code that `pair` most likely stands for, and its cost. None if unclear."""
    if pair in STATE_CODES:
        return pair, 0
    found: dict[int, set[str]] = {}
    for a in pair[0] + TO_STATE.get(pair[0], ""):
        for b in pair[1] + TO_STATE.get(pair[1], ""):
            if a + b in STATE_CODES:
                cost = sum(0 if new == old else 1 if old.isdigit() else 2 for new, old in zip(a + b, pair))
                found.setdefault(cost, set()).add(a + b)
    if not found:
        return None
    cost = min(found)
    # Two equally good codes: guessing would put a wrong number in the records.
    return (found[cost].pop(), cost) if len(found[cost]) == 1 else None


def _fit(text: str, layout: str) -> tuple[int, str, int] | None:
    """Force `text` into `layout`. Returns cost, corrected text and number of changes, or None if it cannot fit."""
    cost, out = 0, []
    for i, (ch, kind) in enumerate(zip(text, layout)):
        if kind == "S":
            if i == 0:
                if (step := _state(text[:2])) is None:
                    return None
                out.append(step[0])
                cost += step[1]
            continue
        if kind in "BH":
            step = (kind, int(ch != kind)) if ch == kind or (kind == "B" and ch == "8") else None
        elif kind == "D":
            step = (ch, 0) if ch.isdigit() else TO_DIGIT.get(ch)
        else:
            step = (ch, 0) if ch.isalpha() and ch not in "OI" else TO_SERIES.get(ch)
        if step is None:
            return None
        out.append(step[0])
        cost += step[1]
    fixed = "".join(out)
    return (cost, fixed, sum(a != b for a, b in zip(fixed, text))) if is_valid_plate(fixed) else None


def correct_plate(raw: str) -> Plate:
    """Best Indian number for a raw OCR reading. If nothing fits, returns the normalised text marked invalid."""
    norm = normalise(raw)
    best: tuple[tuple, Plate] | None = None
    for text in dict.fromkeys((norm, norm.replace("IND", ""))):
        for start in range(min(3, len(text)) + 1):
            for end in range(min(3, len(text) - start) + 1):
                body = text[start:len(text) - end]
                for rank, layout in enumerate(_layouts(len(body))):
                    if (fit := _fit(body, layout)) is None:
                        continue
                    cost = fit[0] + DROP_COST * (start + end)
                    if cost > MAX_COST:
                        continue
                    key = (cost, -len(body), rank)
                    if best is None or key < best[0]:
                        best = key, Plate(fit[1], True, fit[2], start + end, cost)
    return best[1] if best else Plate(norm, False, 0, 0)
