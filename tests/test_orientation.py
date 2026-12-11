import numpy as np
import pytest

from src.dataprep import orientation as ori
from src.dataprep.neardup import dihedral
from tests.fake_npds import INVERSE


@pytest.mark.parametrize("k", range(8))
def test_inverse_table(k):
    img = np.arange(12).reshape(3, 4)
    assert (dihedral(dihedral(img, k), INVERSE[k]) == img).all()


def line(text, conf=0.9, x=0, y=0, w=100, h=20):
    return ori.Line(text, conf, x, y, w, h)


def test_two_line_plate_is_joined_top_to_bottom():
    r = ori.read_lines([line("AB1234", y=40), line("MH12", y=0)])
    assert (r.text, r.plate) == ("MH12AB1234", "MH12AB1234")


def test_one_line_split_into_pieces_is_joined_left_to_right():
    assert ori.read_lines([line("AB1234", x=60, y=1), line("MH12", x=0, y=3)]).text == "MH12AB1234"


def test_tall_lines_are_ignored():
    assert ori.read_lines([line("MH12AB1234", w=20, h=100)]) == ori.Reading()


def readings(**at):
    out = [ori.Reading("X1", 0.4) for _ in range(8)]
    for k, r in at.items():
        out[int(k[1:])] = r
    return out


def test_format_match_beats_confidence():
    v = ori.decide(readings(k0=ori.Reading("HZ1AB2WH9", 0.99), k2=ori.Reading("MH12AB1234", 0.94, "MH12AB1234")))
    assert (v.defect, v.how) == ("upside down", "format")


def test_low_confidence_format_match_is_not_trusted():
    v = ori.decide(readings(k0=ori.Reading("GJ01TG622", 0.80), k2=ori.Reading("OR9G6220", 0.80, "OR9G6220")))
    assert v.defect == ori.UNKNOWN


def test_close_call_is_unknown():
    v = ori.decide(readings(k0=ori.Reading("ABCD1234", 0.90), k4=ori.Reading("ABCO1234", 0.85)))
    assert v.defect == ori.UNKNOWN


def test_clear_confidence_win():
    v = ori.decide(readings(k4=ori.Reading("ABCD1234", 0.95)))
    assert (v.defect, v.how) == ("mirrored", "confidence")
