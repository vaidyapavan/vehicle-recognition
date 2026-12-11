import sys
import textwrap

import numpy as np
import pytest

from src.anpr import preprocess as pp
from src.anpr.lines import TextLine
from src.anpr.ocr_client import OcrClient, OcrError
from src.anpr.pipeline import Anpr

# ---------------------------------------------------------------- crops


def test_cut_stops_at_the_edge():
    img = np.zeros((100, 200, 3), np.uint8)
    assert pp.cut(img, (-5, -5, 50, 20)).shape[:2] <= (30, 60)
    assert pp.cut(img, (190, 90, 260, 140)).size
    assert pp.cut(img, (50, 40, 50, 40)).size        # an empty box still gives something


def test_cut_is_a_copy():
    img = np.zeros((100, 200, 3), np.uint8)
    pp.cut(img, (10, 10, 50, 30))[:] = 255
    assert img.max() == 0


def test_enlarge_leaves_big_crops_alone_and_limits_tiny_ones():
    assert pp.enlarge(np.zeros((200, 600, 3), np.uint8), 96).shape[:2] == (200, 600)
    assert pp.enlarge(np.zeros((32, 100, 3), np.uint8), 96).shape[:2] == (96, 300)
    assert pp.enlarge(np.zeros((3, 10, 3), np.uint8), 96).shape[0] == 24


@pytest.mark.parametrize("shape", [(1, 1, 3), (2, 400, 3), (30, 90, 3), (700, 1500, 3)])
def test_readings_cope_with_any_size(shape):
    out = pp.readings(np.full(shape, 90, np.uint8))
    assert len(out) == len(pp.READINGS) and all(im.dtype == np.uint8 and im.ndim == 3 for im in out)


def test_straighten_levels_the_text():
    import cv2
    img = np.zeros((200, 300, 3), np.uint8)
    quad = cv2.boxPoints(((150, 100), (200, 40), 20)).astype(np.float32)
    cv2.fillPoly(img, [quad.astype(int)], (255, 255, 255))
    from src.anpr.lines import ordered_quad
    ys, xs = np.where(pp.straighten(img, ordered_quad(quad))[..., 0] > 128)
    assert abs((ys.max() - ys.min()) - 40) < 6 and abs((xs.max() - xs.min()) - 200) < 8


# ---------------------------------------------------------------- pipeline


class FakeDetector:
    def __init__(self, *found):
        self.found = list(found)

    def __call__(self, image):
        return self.found


class FakeReader:
    """Reads a crop's number from its top-left pixel, which the test paints."""

    def __init__(self, texts):
        self.texts, self.calls = texts, 0

    def read(self, images):
        self.calls += 1
        out = []
        for im in images:
            h, w = im.shape[:2]
            t = self.texts.get(int(im[h // 2, w // 2, 0]), "")
            out.append([TextLine(t, 0.95, ((0, 0), (w, 0), (w, h), (0, h)))] if t else [])
        return out


def scene(*patches):
    img = np.zeros((400, 600, 3), np.uint8)
    for (x1, y1, x2, y2), value in patches:
        img[y1:y2, x1:x2] = value
    return img


def test_no_plate():
    reader = FakeReader({})
    r = Anpr(FakeDetector(), reader)(scene())
    assert r.best is None and r.text == "" and r.confidence == 0 and reader.calls == 0


def test_one_plate():
    box = (100, 100, 300, 150)
    r = Anpr(FakeDetector((box, 0.9)), FakeReader({200: "GJ01 RU1460"}))(scene((box, 200)))
    assert r.text == "GJ01RU1460" and r.best.is_valid_format and r.best.trusted and r.best.box == box
    assert r.best.raw_text == "GJ01 RU1460" and r.best.detection_confidence == 0.9


def test_largest_readable_plate_comes_first():
    near, far, sign = (50, 200, 250, 260), (400, 50, 440, 62), (0, 0, 590, 40)
    img = scene((sign, 60), (near, 200), (far, 120))
    r = Anpr(FakeDetector((far, 0.95), (sign, 0.7), (near, 0.8)),
             FakeReader({200: "GJ01RU1460", 120: "MH12AB1234", 60: "KEEP LEFT"}))(img)
    assert [p.text for p in r.plates] == ["GJ01RU1460", "MH12AB1234", "KEEPLEFT"]
    assert not r.plates[2].is_valid_format and not r.plates[2].trusted


def test_unreadable_plate_is_reported_not_hidden():
    box = (100, 100, 300, 150)
    r = Anpr(FakeDetector((box, 0.9)), FakeReader({}))(scene((box, 200)))
    assert len(r.plates) == 1 and r.text == "" and not r.best.trusted


def test_only_the_best_few_detections_are_read():
    found = [((i * 10, 0, i * 10 + 8, 8), 0.5 + i / 100) for i in range(20)]
    r = Anpr(FakeDetector(*found), FakeReader({}), max_plates=3)(scene())
    assert len(r.plates) == 3 and min(p.detection_confidence for p in r.plates) == pytest.approx(0.67)


# ---------------------------------------------------------------- OCR helper process

FAKE_WORKER = textwrap.dedent("""
    import json, struct, sys, time
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    def reply(m):
        b = json.dumps(m).encode(); out.write(struct.pack(">I", len(b)) + b); out.flush()
    if "nostart" in sys.argv: sys.exit(3)
    reply({"ready": True})
    while True:
        head = inp.read(4)
        if len(head) < 4: break
        shapes = json.loads(inp.read(struct.unpack(">I", head)[0]))["shapes"]
        data = [inp.read(h * w * c) for h, w, c in shapes]
        first = data[0][0]
        if first == 66: sys.exit(1)                    # crash
        if first == 77: time.sleep(60)                 # hang
        if first == 88: reply({"error": "ValueError: bad"}); continue
        reply({"lines": [[[f"{h}x{w}:{d[0]}", 0.5, [[0, 0], [w, 0], [w, h], [0, h]]]] for (h, w, c), d in zip(shapes, data)]})
""")


@pytest.fixture
def client(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(FAKE_WORKER)
    c = OcrClient("unused", log=tmp_path / "log", start_timeout=10, timeout=1, command=[sys.executable, "-I", str(script)])
    yield c
    c.close()


def image(value, h=4, w=6):
    return np.full((h, w, 3), value, np.uint8)


def test_client_round_trip(client):
    got = client.read([image(5), image(9, 10, 20)])
    assert [ls[0].text for ls in got] == ["4x6:5", "10x20:9"] and got[1][0].quad[2] == (20, 10)
    assert client.read([]) == []


def test_client_sends_a_slice_of_a_larger_photo(client):
    big = np.arange(30 * 40 * 3, dtype=np.uint8).reshape(30, 40, 3)
    part = big[5:9, 7:13]
    assert client.read([part])[0][0].text == f"4x6:{part[0, 0, 0]}"


@pytest.mark.parametrize("value", [66, 77])
def test_client_recovers_after_a_crash_or_hang(client, value):
    with pytest.raises(OcrError):
        client.read([image(value)])
    assert client.read([image(5)])[0][0].text == "4x6:5"


def test_one_bad_photo_does_not_stop_the_helper(client):
    client.start()
    pid = client._proc.pid
    with pytest.raises(OcrError, match="bad"):
        client.read([image(88)])
    assert client.read([image(5)]) and client._proc.pid == pid


def test_helper_that_cannot_start(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(FAKE_WORKER)
    with pytest.raises(OcrError, match="did not start"):
        OcrClient("unused", log=tmp_path / "log", start_timeout=10, command=[sys.executable, "-I", str(script), "nostart"]).start()


def test_wrong_image_type_is_refused(client):
    with pytest.raises(ValueError):
        client.read([np.zeros((4, 6), np.uint8)])
    with pytest.raises(ValueError):
        client.read([np.zeros((4, 6, 3), np.float32)])


def test_closing_ends_the_helper(client):
    client.start()
    proc = client._proc
    client.close()
    assert proc.poll() is not None
