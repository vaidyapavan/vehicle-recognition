import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from src.anpr import evaluate as ev
from src.anpr.labels import Label, Task, read_labels, read_tasks, write_labels, write_tasks
from src.anpr.lines import TextLine
from src.anpr.tags import sharpness, suggest

spec = importlib.util.spec_from_file_location("label_plates", Path(__file__).parents[1] / "scripts/label_plates.py")
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "crops").mkdir()
    (tmp_path / "crops/a.png").write_bytes(b"png-bytes")
    write_tasks(tmp_path, [Task("a", "a.png", "nowhere.jpg", "0 0 1 1", prefill="GJ01RU1460", confidence="0.9"),
                           Task("b", "b.png", "nowhere.jpg", "0 0 1 1", prefill="GJ01", confidence="0.2")])
    return tmp_path


@pytest.fixture
def server(folder):
    s = ThreadingHTTPServer(("127.0.0.1", 0), page.handler(page.Store(folder, "tester"), "KEY"))
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def ask(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=5)
        c.request(method, path, None if body is None else json.dumps(body))
        r = c.getresponse()
        return r.status, r.read()
    yield ask
    s.shutdown()
    s.server_close()


def test_least_certain_plates_come_first(folder):
    assert list(page.Store(folder, "x").tasks) == ["b", "a"]


def test_plates_where_two_readings_differ_come_first(folder):
    write_labels(folder, {"a": Label("a", "ok", "GJ01RU1468")}, "second.csv")
    tasks = page.Store(folder, "x", "second.csv").tasks
    assert list(tasks) == ["a", "b"] and "GJ01RU1460 and GJ01RU1468" in tasks["a"].note


def test_plates_the_second_reader_gave_up_on_come_last(folder):
    write_labels(folder, {"b": Label("b", "unreadable"), "a": Label("a", "ok", "GJ01RU1460")}, "second.csv")
    tasks = page.Store(folder, "x", "second.csv").tasks
    assert list(tasks) == ["a", "b"] and not tasks["a"].note


def test_label_is_saved_at_once(server, folder):
    status, body = server("POST", "/KEY/api/save", {"id": "a", "status": "ok", "text": "gj 01-ru 1460", "tags": "blurred;nonsense"})
    assert status == 200 and json.loads(body)["text"] == "GJ01RU1460"
    saved = read_labels(folder)["a"]
    assert (saved.status, saved.text, saved.tags, saved.labelled_by) == ("ok", "GJ01RU1460", "blurred", "tester") and saved.updated
    _, body = server("GET", "/KEY/api/tasks")
    assert [bool(t["label"]) for t in json.loads(body)["tasks"]] == [False, True]


def test_answers_survive_a_restart(server, folder):
    server("POST", "/KEY/api/save", {"id": "a", "status": "ok", "text": "GJ01RU1460", "tags": ""})
    server("POST", "/KEY/api/save", {"id": "b", "status": "unreadable", "text": "GJ01", "tags": ""})
    server("POST", "/KEY/api/save", {"id": "a", "status": "turned", "text": "", "tags": ""})
    again = page.Store(folder, "x").labels
    assert again["a"].status == "turned" and again["b"].text == ""


@pytest.mark.parametrize("path", ["/", "/WRONG/", "/WRONG/api/tasks", "/KEYX/crop?id=a", "/favicon.ico"])
def test_nothing_is_served_without_the_key(server, path):
    assert server("GET", path)[0] == 403
    assert server("POST", path, {"id": "a", "status": "ok", "text": "X", "tags": ""})[0] == 403


@pytest.mark.parametrize("path", ["/KEY/crop?id=../labels", "/KEY/crop?id=", "/KEY/crop", "/KEY/../../etc/passwd", "/KEY/label.html", "/KEY/photo?id=a"])
def test_only_listed_pictures_are_served(server, path):
    assert server("GET", path)[0] == 404


def test_pages_that_should_work(server):
    assert server("GET", "/KEY/crop?id=a") == (200, b"png-bytes")
    assert server("GET", "/KEY")[0] == 302
    assert b"<title>" in server("GET", "/KEY/")[1]


@pytest.mark.parametrize("msg", [{}, [], {"id": "zzz", "status": "ok", "text": "A", "tags": ""}, {"id": "a", "status": "great", "text": "A", "tags": ""},
                                 {"id": "a", "status": "ok", "text": " - ", "tags": ""}, {"id": "a", "status": "ok", "text": 5, "tags": ""},
                                 {"id": "a", "status": "ok", "text": "A" * 9000, "tags": ""}])
def test_nonsense_is_refused(server, folder, msg):
    assert server("POST", "/KEY/api/save", msg)[0] == 400
    assert read_labels(folder) == {}


def test_files_round_trip(folder):
    assert read_tasks(folder)[0].prefill == "GJ01RU1460"
    assert read_labels(folder) == {} and read_tasks(folder / "none") == []


# ---------------------------------------------------------------- tags

def quad(x, y, w, h):
    return ((x, y), (x + w, y), (x + w, y + h), (x, y + h))


def test_tags():
    import cv2
    rng = np.random.default_rng(0)
    photo = np.full((200, 200, 3), 120, np.uint8)
    sharp = np.full((60, 240, 3), 230, np.uint8)
    cv2.putText(sharp, "GJ01RU1460", (5, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)
    one = [TextLine("GJ01RU1460", .9, quad(5, 10, 220, 40))]
    two = [TextLine("GJ01", .9, quad(5, 0, 120, 25)), TextLine("RU1460", .9, quad(5, 32, 160, 25)), TextLine("IND", .9, quad(0, 20, 10, 5))]
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6)
    assert suggest(photo, sharp, one) == []
    assert suggest(photo // 3, sharp, one) == ["dark"]
    assert "two lines" in suggest(photo, sharp, two)
    assert suggest(photo, blurred, one) == ["blurred"] and sharpness(blurred) < sharpness(sharp)
    tilted = [TextLine("GJ01RU1460", .9, ((0, 0), (200, 80), (190, 115), (-10, 35)))]
    assert "tilted" in suggest(photo, sharp, tilted)
    assert "two lines" in suggest(photo, rng.integers(0, 255, (80, 100, 3), dtype=np.uint8), [])


# ---------------------------------------------------------------- scores

def r(truth, text, valid=True, trusted=True, group=""):
    return ev.Reading(truth, text, valid, trusted, group)


@pytest.mark.parametrize("a,b,d", [("", "", 0), ("ABC", "ABC", 0), ("ABC", "", 3), ("", "AB", 2), ("GJ01", "GJ1", 1), ("KITTEN", "SITTING", 3)])
def test_edit_distance(a, b, d):
    assert ev.edit_distance(a, b) == ev.edit_distance(b, a) == d


def test_summary():
    s = ev.summary([r("GJ01RU1460", "GJ01RU1460"), r("GJ01RU1460", "GJ01RU1468"), r("GJ01RU1460", "", False, False), r("GJ01RU1460", "GJ01RU1460", trusted=False)])
    assert s["exact"] == 0.5 and s["characters"] == pytest.approx(1 - 11 / 40) and s["valid_format"] == 0.75
    assert (s["trusted"], s["trusted_wrong"]) == (2, 1)


def test_interval_resamples_vehicles():
    many = [r("A", "A", group="bus")] * 30 + [r("A", "B", group="car")] * 30
    assert ev.interval(many, ev.exact) == (0, 1)           # two vehicles only: nothing is certain
    lo, hi = ev.interval([r("A", "A" if i % 2 else "B") for i in range(60)], ev.exact)
    assert 0.3 < lo < 0.5 < hi < 0.7


def test_empty():
    assert ev.summary([])["plates"] == 0
