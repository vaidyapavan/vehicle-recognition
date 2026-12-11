import numpy as np
import pytest

from src.detection.conditions import CONDITIONS
from src.detection.evaluate import ImageResult, best_threshold, interval, iou_matrix, main_plate_found, match, score


def res(truth, boxes, conf, name="a", group="g"):
    as_boxes = lambda x: np.array(x, float).reshape(-1, 4)  # noqa: E731
    return ImageResult(name, group, as_boxes(truth), as_boxes(boxes), np.array(conf, float))


A, B = [0, 0, 100, 50], [200, 200, 300, 250]


def test_iou():
    m = iou_matrix(np.array([A], float), np.array([A, B, [0, 0, 50, 50]], float))
    assert m.tolist() == [[1.0, 0.0, 0.5]]


def test_a_plate_counts_once():
    found, wrong = match(res([A], [A, A], [0.9, 0.8]), 0.5)
    assert found.tolist() == [True] and wrong == 1


def test_threshold_hides_detections():
    r = [res([A, B], [A, B], [0.9, 0.3])]
    s = score(r, 0.5)
    assert (s.plates, s.found, s.wrong) == (2, 1, 0) and s.recall == 0.5 and s.precision == 1.0


def test_confident_detection_chooses_first():
    near = [0, 0, 100, 60]
    found, wrong = match(res([A], [near, A], [0.6, 0.9]), 0.5)
    assert found.all() and wrong == 1


def test_image_with_no_plate_or_no_detection():
    s = score([res([], [A], [0.9]), res([A], [], [])], 0.5)
    assert (s.plates, s.found, s.wrong) == (1, 0, 1)


def test_best_threshold_separates_good_from_bad():
    r = [res([A], [A, B], [0.8, 0.4], name=str(i)) for i in range(5)]
    assert 0.4 < best_threshold(r) <= 0.8


def test_main_plate_is_the_largest():
    small = [0, 0, 20, 10]
    assert main_plate_found([res([small, B], [B], [0.9])], 0.5) == 1.0
    assert main_plate_found([res([small, B], [small], [0.9])], 0.5) == 0.0


def test_interval_resamples_vehicles():
    one = [res([A], [A] if i < 5 else [], [0.9] if i < 5 else [], group="same") for i in range(10)]
    many = [res([A], [A] if i < 5 else [], [0.9] if i < 5 else [], group=str(i)) for i in range(10)]
    f = lambda x: score(x, 0.5).recall  # noqa: E731
    assert interval(one, f) == (0.5, 0.5)
    lo, hi = interval(many, f)
    assert lo < 0.4 and hi > 0.6


@pytest.mark.parametrize("name", CONDITIONS)
def test_conditions_are_repeatable_and_keep_the_shape(name):
    img = np.random.default_rng(0).integers(0, 255, (640, 640, 1), dtype=np.uint8).repeat(3, 2)
    a, b = CONDITIONS[name](img), CONDITIONS[name](img)
    assert a.shape == img.shape and a.dtype == np.uint8 and (a == b).all()
    if name == "colour":
        assert np.ptp(a.reshape(-1, 3).astype(int), axis=1).max() > 30
