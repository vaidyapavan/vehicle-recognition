import math
import random

import numpy as np
import pytest

from src.anpr.lines import TextLine, join, ordered_quad, rows, slope
from src.anpr.reading import Candidate, read_plate, settle


def line(text, x, y, w, h, conf=0.9, tilt=0.0, about=(0, 0), start=0):
    """A text line, optionally with the whole plate turned and the corner list starting anywhere."""
    a = math.radians(tilt)
    pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    pts = [((px - about[0]) * math.cos(a) - (py - about[1]) * math.sin(a) + about[0],
            (px - about[0]) * math.sin(a) + (py - about[1]) * math.cos(a) + about[1]) for px, py in pts]
    return TextLine(text, conf, tuple(pts[start:] + pts[:start]))


@pytest.mark.parametrize("tilt", [-25, -10, 0, 10, 25])
@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_corner_order_does_not_matter(tilt, start):
    ln = line("GJ01", 50, 40, 200, 40, tilt=tilt, about=(150, 60), start=start)
    assert slope(ln.quad) == pytest.approx(tilt, abs=0.5)


@pytest.mark.parametrize("tilt", [-25, 0, 25])
def test_two_line_plate_is_read_top_to_bottom(tilt):
    kw = dict(tilt=tilt, about=(150, 100))
    parts = [line("RU1460", 40, 110, 220, 60, **kw), line("GJ01", 90, 30, 130, 60, **kw)]
    for _ in range(4):
        random.shuffle(parts)
        assert join(parts)[0] == "GJ01 RU1460"


def test_one_line_read_in_pieces_is_joined_left_to_right():
    parts = [line("1460", 200, 12, 100, 40), line("IND", 0, 30, 20, 14), line("GJ01", 30, 10, 80, 40), line("RU", 120, 11, 60, 40)]
    assert [[ln.text for ln in r] for r in rows(parts)] == [["IND", "GJ01", "RU", "1460"]]


def test_confidence_counts_characters():
    assert join([line("GJ01", 0, 0, 80, 20, conf=1.0), line("RU1460", 0, 40, 120, 20, conf=0.5)])[1] == pytest.approx(0.7)
    assert join([]) == ("", 0.0)


# ---------------------------------------------------------------- lines that do not belong

def test_makers_name_above_the_plate_is_ignored():
    c = read_plate([line("HONDA", 60, 0, 100, 20), line("UP78", 70, 40, 90, 40), line("DL1495", 40, 90, 150, 40)])
    assert (c.text, c.valid) == ("UP78DL1495", True) and c.raw == "HONDA UP78 DL1495"


def test_second_plate_below_is_ignored():
    c = read_plate([line("GJ01", 60, 0, 100, 40), line("LH6630", 40, 50, 150, 40), line("6630", 60, 110, 80, 20)])
    assert c.text == "GJ01LH6630"


def test_ind_mark_costs_nothing():
    clean = read_plate([line("GJ01RU1460", 30, 0, 200, 40)])
    marked = read_plate([line("IND", 0, 20, 20, 14), line("GJ01RU1460", 30, 0, 200, 40)])
    assert marked.text == clean.text and marked.cost == clean.cost == 0


def test_leaving_out_a_line_lowers_the_weight():
    a = read_plate([line("GJ01RU1460", 0, 0, 200, 40)])
    b = read_plate([line("GJ01RU1460", 0, 0, 200, 40), line("SUZUKI", 0, 60, 100, 20)])
    assert b.text == a.text and b.weight < a.weight


def test_nothing_readable():
    assert read_plate([]) == Candidate()
    c = read_plate([line("HORN OK", 0, 0, 100, 20)])
    assert not c.valid and c.text == "HORNOK" and c.weight == 0


def test_a_photo_full_of_text_does_not_hang():
    c = read_plate([line("GJ01RU1460", 0, 0, 200, 60)] + [line(f"WORD{i}", 0, 70 + 15 * i, 60, 10) for i in range(40)])
    assert len(c.raw.split()) == 41


# ---------------------------------------------------------------- voting

def cand(text, conf=0.9, valid=True, cost=0.0):
    return Candidate(text, valid, conf, cost, text)


def test_majority_wins():
    v = settle([cand("GJ01RU1460"), cand("GJ01RU1460"), cand("GJ01RU1468", 0.99)])
    assert v.text == "GJ01RU1460" and v.confidence == pytest.approx(0.6)


def test_valid_beats_invalid():
    v = settle([cand("J01RU1460", 0.99, False), cand("GJ01RU1460", 0.4)])
    assert v.valid and v.text == "GJ01RU1460" and v.confidence < 0.5


def test_full_agreement_is_confident_and_a_lone_reading_is_not():
    assert settle([cand("GJ01RU1460", 0.97)] * 4).confidence > 0.9
    assert settle([cand("GJ01RU1460", 0.97)] + [Candidate()] * 3).confidence < 0.3


def test_nothing_valid():
    v = settle([cand("J01RU", 0.9, False), Candidate()])
    assert (v.text, v.valid) == ("J01RU", False) and v.confidence < 0.5
    assert settle([]).text == ""
