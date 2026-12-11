import numpy as np
import pytest

from src.detection.evaluate import ImageResult, average_precision
from src.detection.plate_detector import BORDER, GREY, SIZE, fit_to_canvas


@pytest.mark.parametrize("w,h", [(640, 640), (1920, 1080), (1080, 1920), (320, 200), (3, 900)])
def test_boxes_come_back_to_where_they_were(w, h):
    img = np.full((h, w, 3), 255, np.uint8)
    canvas, fit = fit_to_canvas(img)
    assert canvas.shape == (SIZE, SIZE, 3)
    for edge in (canvas[:BORDER], canvas[-BORDER:], canvas[:, :BORDER], canvas[:, -BORDER:]):
        assert (edge == GREY).all()
    ys, xs = np.nonzero(canvas[..., 0] > 200)
    back = fit.to_image([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], w, h)[0]
    assert np.allclose(back, [0, 0, w, h], atol=1 / fit.scale)


def test_boxes_are_clipped_to_the_image():
    _, fit = fit_to_canvas(np.zeros((100, 100, 3), np.uint8))
    assert fit.to_image([0, 0, SIZE, SIZE], 100, 100).tolist() == [[0, 0, 100, 100]]


def test_no_boxes():
    _, fit = fit_to_canvas(np.zeros((100, 100, 3), np.uint8))
    assert fit.to_image(np.zeros((0, 4)), 100, 100).shape == (0, 4)


def test_average_precision():
    pytest.importorskip("ultralytics")
    box = np.array([[0, 0, 100, 100]], float)
    one = [ImageResult("a", "g", box, box, np.array([0.9]))]
    assert average_precision(one)[1] > 0.99
    loose = [ImageResult("a", "g", box, np.array([[0, 0, 100, 70]], float), np.array([0.9]))]  # IoU 0.7
    m50, m5095 = average_precision(loose)
    assert m50 > 0.99 and 0.4 < m5095 < 0.55
    assert average_precision([ImageResult("a", "g", box, box + 500, np.array([0.9]))])[0] < 0.01
