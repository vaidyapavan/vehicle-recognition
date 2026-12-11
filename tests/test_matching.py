import numpy as np
import pytest

from src.anpr.lines import TextLine
from src.anpr.pipeline import Anpr
from src.detection.vehicle_detector import Vehicle, main_vehicle
from src.matching import evaluate as ev
from src.matching.calibrate import Calibration, fit, fit_probability
from src.matching.compare import VehicleMatcher
from src.matching.conditions import CONDITIONS
from src.matching.crops import crops, front_box, hide_plate, square
from src.matching.decide import DIFFERENT, REVIEW, SAME, PlateReading, Thresholds, decide, distance, similarity

AT = Thresholds(same_at=0.9, different_at=0.3)


def good(text, conf=0.95):
    return PlateReading(text, conf, True, True)


def weak(text, conf=0.3, valid=True):
    return PlateReading(text, conf, valid, False)


NONE = PlateReading()

# ---------------------------------------------------------------- decisions


def test_same_number_is_the_same_vehicle_whatever_it_looks_like():
    for visual in (0.95, 0.5, 0.1, None):
        assert decide(good("MH12AB1234"), good("MH12AB1234"), visual, AT).decision == SAME


def test_same_number_on_a_different_looking_vehicle_warns_of_a_swapped_plate():
    assert "swapped" in decide(good("MH12AB1234"), good("MH12AB1234"), 0.1, AT).warning
    assert not decide(good("MH12AB1234"), good("MH12AB1234"), 0.5, AT).warning
    assert not decide(good("MH12AB1234"), good("MH12AB1234"), None, AT).warning


def test_different_numbers_raise_the_alarm_even_if_the_vehicles_look_alike():
    d = decide(good("MH12AB1234"), good("MH14CD5678"), 0.99, AT)
    assert d.decision == DIFFERENT and d.fraud_alert


@pytest.mark.parametrize("a,b", [("GJ18Z6275", "GJ1BZ6275"), ("MH12AB1234", "MH12AB1235"), ("GJ27DC5873", "GJ27QC5873"), ("GJ06ED7777", "GJ06E7777")])
def test_one_character_apart_goes_to_a_person_not_to_an_alarm(a, b):
    for visual in (0.99, 0.01, None):
        d = decide(good(a), good(b), visual, AT)
        assert d.decision == REVIEW and not d.fraud_alert


@pytest.mark.parametrize("first,second", [(NONE, good("MH12AB1234")), (good("MH12AB1234"), NONE), (NONE, NONE), (weak("MH12", valid=False), NONE)])
def test_without_a_number_looks_decide(first, second):
    assert decide(first, second, 0.95, AT).decision == SAME
    assert decide(first, second, 0.6, AT).decision == REVIEW
    d = decide(first, second, 0.1, AT)
    assert d.decision == DIFFERENT and not d.fraud_alert        # an open bonnet can look like another vehicle


def test_looks_alone_come_with_a_caution():
    assert "looks alone" in decide(NONE, NONE, 0.95, AT).warning


def test_nothing_to_go_on():
    d = decide(NONE, good("MH12AB1234"), None, AT)
    assert d.decision == REVIEW and d.confidence == 0 and d.visual_similarity is None and d.plate_similarity is None


def test_uncertain_but_equal_numbers_support_each_other():
    assert decide(weak("MH12AB1234"), good("MH12AB1234"), 0.6, AT).decision == SAME
    assert decide(weak("MH12AB1234"), good("MH12AB1234"), 0.1, AT).decision == DIFFERENT


def test_uncertain_and_quite_different_numbers_stop_a_match_on_looks():
    assert decide(weak("MH14CD5678"), good("MH12AB1234"), 0.97, AT).decision == REVIEW


def test_the_order_of_the_photos_does_not_change_the_decision():
    rng = np.random.default_rng(0)
    texts = ["MH12AB1234", "MH12AB1235", "GJ18Z6275", ""]
    for _ in range(300):
        a, b = (PlateReading(t, round(float(rng.random()), 2), bool(t), bool(t) and bool(rng.random() > .5)) for t in rng.choice(texts, 2))
        v = None if rng.random() < .2 else float(rng.random())
        x, y = decide(a, b, v, AT), decide(b, a, v, AT)
        assert (x.decision, x.confidence, x.fraud_alert) == (y.decision, y.confidence, y.fraud_alert)
        assert 0 <= x.confidence <= 1 and x.reason


def test_distance():
    assert distance("", "ABC") == 3 and distance("GJ01", "GJ01") == 0
    assert distance("GJ18", "GJ1B") == 0.5 and distance("GJ18", "GJ14") == 1
    assert similarity("", "") == 1 and similarity("AB", "CD") == pytest.approx(0)


# ---------------------------------------------------------------- crops


def test_front_stays_inside_the_vehicle_and_follows_the_plate():
    vehicle = (100, 50, 500, 450)
    x1, y1, x2, y2 = front_box(vehicle, (260, 380, 340, 400))        # 80 px = 500 mm
    assert vehicle[0] <= x1 < x2 <= vehicle[2] and vehicle[1] <= y1 < y2 <= vehicle[3]
    assert x2 - x1 == pytest.approx(400) and y1 == pytest.approx(50)
    x1, y1, x2, y2 = front_box(vehicle, (290, 380, 310, 385))        # further away: a smaller part
    assert x2 - x1 == pytest.approx(104) and (x1 + x2) / 2 == pytest.approx(300)


def test_front_without_a_plate_leaves_out_the_top():
    assert front_box((0, 0, 100, 200), None) == (0, 60, 100, 200)


def test_plate_outside_the_vehicle_falls_back_to_the_vehicle():
    assert front_box((0, 0, 100, 100), (400, 400, 480, 420)) == (0, 0, 100, 100)


def test_the_number_is_hidden_and_the_photo_is_not_changed():
    img = np.random.default_rng(0).integers(0, 255, (100, 200, 3), dtype=np.uint8)
    before = img.copy()
    out = hide_plate(img, (50, 40, 100, 60))
    assert (img == before).all() and (out[40:60, 50:100] == out[50, 75]).all()
    assert hide_plate(img, None) is img


def test_crops_cope_with_boxes_past_the_edge():
    img = np.zeros((100, 200, 3), np.uint8)
    for box in [(-20, -20, 300, 300), (199, 99, 250, 150), (50, 50, 50, 50)]:
        assert all(c.size for c in crops(img, box, None).values())


def test_square_keeps_the_shape():
    out = square(np.full((50, 200, 3), 255, np.uint8), 224)
    assert out.shape == (224, 224, 3) and (out[112] == 255).all() and (out[:80] == 114).all()


@pytest.mark.parametrize("name", CONDITIONS)
def test_conditions_keep_the_size_and_are_repeatable(name):
    img = np.random.default_rng(1).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    before = img.copy()
    a, b = (CONDITIONS[name](img, (20, 20, 140, 110)) for _ in range(2))
    assert a.shape == img.shape and a.dtype == np.uint8 and (a == b).all() and (img == before).all()


# ---------------------------------------------------------------- calibration and scores


def test_calibration_learns_to_ignore_what_changes():
    rng = np.random.default_rng(0)
    names, rows = [], []
    for v in range(60):
        identity = np.r_[rng.normal(0, 1, 5), np.zeros(5)]
        for _ in range(4):
            rows.append(identity + np.r_[rng.normal(0, .1, 5), rng.normal(0, 8, 5)])     # large changes in the last 5
            names.append(v)
    x = np.array(rows)
    train, test = x[:160], x[160:]
    cal = fit(train, names[:160], keep=5, shrink=.01)
    a, b = np.triu_indices(len(test), 1)
    same = np.array(names[160:])[a] == np.array(names[160:])[b]
    unit = test / np.linalg.norm(test, axis=1, keepdims=True)
    before = ev.auc((unit[a] * unit[b]).sum(1)[same], (unit[a] * unit[b]).sum(1)[~same])
    y = cal.vectors(test)
    after = ev.auc((y[a] * y[b]).sum(1)[same], (y[a] * y[b]).sum(1)[~same])
    assert before < .7 < .99 < after


def test_calibration_needs_repeats():
    with pytest.raises(ValueError):
        fit(np.eye(4), [1, 2, 3, 4])


def test_calibration_file(tmp_path):
    cal = Calibration(np.arange(4.), np.eye(4)[:, :2], 3., -1., "dinov2")
    cal.save(tmp_path / "a" / "c.npz")
    back = Calibration.load(tmp_path / "a" / "c.npz")
    v = np.array([3., 1, 2, 9])
    assert np.allclose(back.vectors(v), cal.vectors(v)) and back.probability(.5) == pytest.approx(cal.probability(.5)) and back.model == "dinov2"


def test_probability_curve():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(.7, .1, 200), rng.normal(.1, .1, 20000)
    slope, offset = fit_probability(pos, neg)
    assert slope > 0 and -offset / slope == pytest.approx(.4, abs=.05)
    assert all(np.isfinite(fit_probability(pos, pos - 5)))      # perfectly separable


def test_scores():
    assert ev.auc(np.array([3., 4]), np.array([1., 2])) == 1 and ev.auc(np.array([1., 1]), np.array([1., 1])) == .5
    assert ev.eer(np.array([3., 4]), np.array([1., 2])) == 0
    rng = np.random.default_rng(0)
    assert ev.eer(rng.normal(size=4000), rng.normal(size=4000)) == pytest.approx(.5, abs=.03)
    assert ev.accept_rate(np.array([.5, .9]), np.linspace(0, .6, 1000), .01) == .5


# ---------------------------------------------------------------- the whole thing


def test_main_vehicle():
    near, far, huge = Vehicle((50, 50, 150, 150), "truck", .9), Vehicle((300, 0, 340, 30), "car", .9), Vehicle((0, 0, 200, 200), "bus", .5)
    assert main_vehicle([]) is None
    assert main_vehicle([far, near]) is near
    assert main_vehicle([near, far], (310, 15, 320, 18)) is far           # the one with the plate
    assert main_vehicle([huge, near], (90, 120, 110, 125)) is near        # the one in front
    assert main_vehicle([near, far], (500, 500, 510, 505)) is near        # a plate that belongs to neither


class FakeReader:
    def __init__(self, texts):
        self.texts = texts

    def read(self, images):
        out = []
        for im in images:
            h, w = im.shape[:2]
            t = self.texts.get(int(im[h // 2, w // 2, 0]), "")
            out.append([TextLine(t, .97, ((0, 0), (w, 0), (w, h), (0, h)))] if t else [])
        return out


def matcher(texts, vehicles=True):
    plate = (140, 150, 180, 160)
    anpr = Anpr(lambda img: [(plate, .9)], FakeReader(texts))
    found = [Vehicle((50, 20, 300, 200), "truck", .9)] if vehicles else []
    embed = lambda ims: np.stack([np.r_[np.eye(3)[int(im[0, 0, 1]) % 3]] for im in ims])
    return VehicleMatcher(anpr, lambda img: found, embed, Calibration(np.zeros(6), np.eye(6), 10., -5.), AT)


def photo(plate_value, look):
    img = np.zeros((240, 400, 3), np.uint8)
    img[..., 1] = look
    img[150:160, 140:180] = plate_value
    return img


def test_compare():
    m = matcher({200: "MH 12 AB 1234", 120: "MH 14 CD 5678"})
    same = m.compare(photo(200, 0), photo(200, 0))
    assert same.decision.decision == SAME and same.first.plate.text == "MH12AB1234" and same.decision.visual_similarity > .9
    assert "swapped" in m.compare(photo(200, 0), photo(200, 1)).decision.warning
    assert m.compare(photo(200, 0), photo(120, 0)).decision.fraud_alert
    unread = m.compare(photo(200, 0), photo(50, 1)).decision
    assert unread.decision == DIFFERENT and unread.plate_similarity is None


def test_compare_without_a_vehicle():
    m = matcher({200: "MH12AB1234"}, vehicles=False)
    assert m.compare(photo(200, 0), photo(200, 0)).decision.decision == SAME
    assert m.compare(photo(200, 0), photo(50, 0)).decision.decision == REVIEW
