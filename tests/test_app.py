"""The application, end to end. Needs the database: scripts/setup.sh"""
from __future__ import annotations

import datetime as dt
import io
import time
from decimal import Decimal

import pytest
from PIL import Image as Pil
from sqlalchemy import select

from src.api import crud_check
from src.api.common import midnight, now
from src.db.models import Audit, Heartbeat, Image, RequestLog, User
from src.db.session import session
from src.reports import stats
from tests.conftest import FakeMatcher, png


def code(r) -> tuple[int, str]:
    return r.status_code, r.json().get("code", "")


def look(c, *args, **kw):
    """Upload a photo and have it recognised."""
    r = c.post("/api/anpr/recognize", files={"file": ("a.png", png(*args, **kw), "image/png")})
    assert r.status_code == 201, r.text
    return r.json()


def vehicle(c, number="MH12AB1234", **kw):
    r = c.post("/api/vehicles", json={"number": number, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def first(c, number="MH12AB1234", image=None, weight="18000"):
    r = c.post("/api/transactions", json={"number": number, "first": {"image_id": image, "weight": weight}})
    assert r.status_code == 201, r.text
    return r.json()


# ---------------------------------------------------------------- signing in

ROUTES = [("GET", "/api/vehicles"), ("POST", "/api/vehicles"), ("GET", "/api/vehicles/1"), ("PUT", "/api/vehicles/1"), ("DELETE", "/api/vehicles/1"),
          ("GET", "/api/transactions"), ("POST", "/api/transactions"), ("GET", "/api/transactions/1"), ("PUT", "/api/transactions/1"), ("DELETE", "/api/transactions/1"),
          ("POST", "/api/transactions/1/first-weight"), ("POST", "/api/transactions/1/second-weight"), ("POST", "/api/transactions/1/compare"),
          ("POST", "/api/anpr/recognize"), ("POST", "/api/images"), ("GET", "/api/images"), ("GET", "/api/images/1"), ("GET", "/api/images/1/file"), ("GET", "/api/images/1/verify"),
          ("GET", "/api/images/1/candidates"), ("PUT", "/api/images/1/conditions"), ("POST", "/api/images/1/recognize"), ("DELETE", "/api/images/1"), ("POST", "/api/compare"),
          ("GET", "/api/matches"), ("GET", "/api/matches/1"), ("POST", "/api/ground-truth/image"), ("POST", "/api/ground-truth/match"), ("GET", "/api/cameras"),
          ("GET", "/api/cameras/0/frame"), ("POST", "/api/cameras/0/capture"), ("GET", "/api/summary"), ("GET", "/api/test"), ("PUT", "/api/test/dates"), ("GET", "/api/crud-test"),
          ("POST", "/api/crud-test"), ("GET", "/api/reports"), ("POST", "/api/reports"), ("GET", "/api/reports/x.pdf")]


@pytest.mark.parametrize("method,path", ROUTES)
def test_every_route_needs_sign_in(anyone, method, path):
    body = {"files": {"file": ("a.png", png(), "image/png")}} if path in ("/api/images", "/api/anpr/recognize") and method == "POST" else {}
    valid = {"POST /api/vehicles": {"number": "MH12AB1234"}, "PUT /api/vehicles/1": {"number": "MH12AB1234", "version": 1}, "POST /api/transactions": {"number": "MH12AB1234"},
             "PUT /api/transactions/1": {"number": "MH12AB1234", "version": 1}, "POST /api/transactions/1/first-weight": {"weight": 1}, "POST /api/transactions/1/second-weight": {"weight": 1},
             "POST /api/transactions/1/compare": {"image_id": 1}, "PUT /api/images/1/conditions": {}, "POST /api/compare": {"first_image_id": 1, "second_image_id": 2},
             "POST /api/ground-truth/image": {"image_id": 1, "number": "MH12AB1234"}, "POST /api/ground-truth/match": {"match_id": 1, "same": True},
             "PUT /api/test/dates": {"start": "2026-01-01"}, "POST /api/reports": {"kind": "final"}}.get(f"{method} {path}")
    if valid is not None:
        body = {"json": valid}
    assert code(anyone.request(method, path, **body)) == (401, "SIGN_IN")


def test_the_list_above_is_complete(app):
    """A new route cannot be forgotten."""
    import re

    listed = {(m, re.sub(r"/(\d+|x\.pdf)(?=/|$)", "/*", p)) for m, p in ROUTES}
    real = {(m.upper(), re.sub(r"\{\w+\}", "*", p)) for p, ops in app.openapi()["paths"].items() for m in ops if p.startswith("/api/")}
    assert real - listed == {("POST", "/api/sign-in"), ("POST", "/api/sign-up"), ("POST", "/api/sign-out")}


PASSWORD = "test-password"


def sign_up(c, username="asha", name="Asha", password=PASSWORD):
    return c.post("/api/sign-up", json={"username": username, "name": name, "password": password})


def sign_in(c, username="asha", password=PASSWORD):
    return c.post("/api/sign-in", json={"username": username, "password": password})


def test_sign_up_then_sign_in(anyone):
    r = sign_up(anyone, " Asha.P ", " Asha Patil ")
    assert r.status_code == 201 and "httponly" in r.headers["set-cookie"].lower()
    assert anyone.get("/api/summary").json()["operator"] == "Asha Patil"
    anyone.post("/api/sign-out", json={})
    assert anyone.get("/api/summary").status_code == 401
    assert code(sign_in(anyone, "asha.p", "wrong-password")) == (401, "WRONG_PASSWORD")
    assert code(sign_in(anyone, "nobody")) == (401, "WRONG_PASSWORD")
    assert sign_in(anyone, "ASHA.P").status_code == 200
    assert anyone.get("/api/summary").json()["operator"] == "Asha Patil"


def test_the_name_goes_on_records(anyone):
    sign_up(anyone, "ravi", "Ravi")
    vehicle(anyone)
    with session() as s:
        assert s.scalar(select(Audit.operator)) == "Ravi"


def test_passwords_are_not_stored(anyone):
    sign_up(anyone)
    with session() as s:
        stored = s.scalar(select(User.password_hash))
    assert PASSWORD not in stored and len(stored) > 100


@pytest.mark.parametrize("username,name,password", [("ab", "Asha", PASSWORD), ("has space", "Asha", PASSWORD), ("<b>x</b>", "Asha", PASSWORD),
                                                    ("x" * 31, "Asha", PASSWORD), ("asha", "  ", PASSWORD), ("asha", "Asha", "short"), ("asha", "x" * 41, PASSWORD)])
def test_a_bad_sign_up_is_refused(anyone, username, name, password):
    assert code(sign_up(anyone, username, name, password)) == (422, "INVALID")


def test_nobody_can_pose_as_someone_else(anyone):
    sign_up(anyone)
    assert code(sign_up(anyone, "ASHA", "Other")) == (409, "USERNAME_TAKEN")
    assert code(sign_up(anyone, "asha2", "asha")) == (409, "NAME_TAKEN")
    assert code(sign_up(anyone, "tester", stats.CRUD_OPERATOR)) == (409, "NAME_TAKEN")


def test_sign_up_can_be_switched_off(app):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from src.api.ai import Recogniser
    from src.api.app import create_app

    with TestClient(create_app(replace(app.state.settings, allow_sign_up=False), Recogniser(load=FakeMatcher))) as c:
        assert code(sign_up(c)) == (403, "SIGN_UP_OFF")


def test_a_cookie_cannot_be_made_up(app, anyone):
    auth = app.state.auth
    real = auth.cookie("Asha")
    assert anyone.get("/api/summary", headers={"cookie": f"{auth.name}={real}"}).status_code == 200
    for bad in ("x", "x.y", real[:-1] + ("0" if real[-1] != "0" else "1"), "." + real.split(".")[1], real.split(".")[0] + "."):
        assert anyone.get("/api/summary", headers={"cookie": f"{auth.name}={bad}"}).status_code == 401


def test_guessing_the_password_is_stopped(anyone):
    sign_up(anyone)
    sign_up(anyone, "ravi", "Ravi")
    for _ in range(8):
        assert sign_in(anyone, password="no").status_code == 401
    assert code(sign_in(anyone)) == (429, "TOO_MANY_TRIES")
    assert sign_in(anyone, "ravi").status_code == 200       # other people can still work


def test_another_site_cannot_change_records(client):
    assert code(client.post("/api/vehicles", json={"number": "MH12AB1234"}, headers={"origin": "http://evil.example"})) == (403, "WRONG_ORIGIN")
    assert client.post("/api/vehicles", json={"number": "MH12AB1234"}, headers={"origin": "http://testserver"}).status_code == 201


# ---------------------------------------------------------------- the CRUD test

def test_crud_test_passes_and_leaves_nothing(client):
    before = [client.get(f"/api/{x}").json()["total"] for x in ("vehicles", "transactions", "images")]
    r = client.post("/api/crud-test")
    assert r.status_code == 201, r.text
    assert [c for c in r.json()["checks"] if not c["passed"] and c["area"] != "Photo upload and storage"] == []
    assert [client.get(f"/api/{x}").json()["total"] for x in ("vehicles", "transactions", "images")] == before == [0, 0, 0]
    assert client.get("/api/crud-test").json()[0]["passed"] == r.json()["passed"]


def test_crud_test_notices_a_fault(client, monkeypatch):
    """A test that cannot fail proves nothing."""
    import src.api.routes_records as rr

    monkeypatch.setattr(rr, "changes", lambda row, new: {})     # updates are quietly thrown away
    failed = {c["name"] for c in client.post("/api/crud-test").json()["checks"] if not c["passed"]}
    assert {"Update it", "Cancel and delete it"} <= failed


def test_crud_test_cannot_run_twice_at_once(client):
    with crud_check._running:
        assert code(client.post("/api/crud-test")) == (409, "RUNNING")


# ---------------------------------------------------------------- vehicle master

def test_vehicle_numbers_are_tidied(client):
    assert vehicle(client, "mh-12 ab 1234")["number"] == "MH12AB1234"
    assert code(client.post("/api/vehicles", json={"number": "MH 12 AB 1234"})) == (409, "DUPLICATE")


@pytest.mark.parametrize("bad", [{"number": ""}, {"number": "ABCD"}, {"number": "MH12AB1234567"}, {"number": "MH12AB1234", "kind": "boat"}, {"number": "MH12AB1234", "phone": "<script>"},
                                 {"number": "MH12AB1234", "owner": "x" * 121}, {"number": "MH12AB1234", "surprise": 1}, {}])
def test_bad_vehicles_are_refused(client, bad):
    r = client.post("/api/vehicles", json=bad)
    assert code(r) == (422, "INVALID") and r.json()["message"]
    assert client.get("/api/vehicles").json()["total"] == 0


def test_editing_an_old_copy_is_refused(client):
    v = vehicle(client, owner="First")
    body = {"number": v["number"], "version": v["version"]}
    assert client.put(f"/api/vehicles/{v['id']}", json=body | {"owner": "Second"}).json()["version"] == v["version"] + 1
    assert code(client.put(f"/api/vehicles/{v['id']}", json=body | {"owner": "Third"})) == (409, "CONFLICT")
    assert client.get(f"/api/vehicles/{v['id']}").json()["owner"] == "Second"


def test_search_treats_wildcards_as_text(client):
    vehicle(client, "MH12AB1234", owner="100% Sugar")
    vehicle(client, "MH12AB9999", owner="Salt")
    find = lambda q: [v["number"] for v in client.get("/api/vehicles", params={"q": q}).json()["items"]]
    assert find("100%") == ["MH12AB1234"] and find("%") == ["MH12AB1234"] and find("_") == []
    assert find("ab 12") == ["MH12AB1234"] and find("salt") == ["MH12AB9999"] and len(find("")) == 2


def test_pages(client):
    for i in range(30):
        vehicle(client, f"MH12AB{1000 + i}")
    a, b = (client.get("/api/vehicles", params={"page": p}).json() for p in (1, 2))
    assert (a["total"], a["pages"], len(a["items"]), len(b["items"])) == (30, 2, 25, 5)
    assert not {v["id"] for v in a["items"]} & {v["id"] for v in b["items"]}


def test_changes_are_in_the_audit_log(client):
    v = vehicle(client)
    client.put(f"/api/vehicles/{v['id']}", json={"number": v["number"], "owner": "New", "version": v["version"]})
    client.delete(f"/api/vehicles/{v['id']}")
    with session() as s:
        rows = list(s.scalars(select(Audit).where(Audit.entity == "vehicle").order_by(Audit.id)))
    assert [(r.action, r.operator) for r in rows] == [(a, "Asha") for a in ("CREATE", "UPDATE", "DELETE")]
    assert rows[1].detail == {"owner": ["", "New"]}


def test_missing_records(client):
    for path in ("vehicles/9", "transactions/9", "images/9", "matches/9", "images/9/file", "images/9/verify"):
        assert code(client.get(f"/api/{path}")) == (404, "NOT_FOUND"), path
    for path in ("vehicles/9", "transactions/9", "images/9"):
        assert code(client.delete(f"/api/{path}")) == (404, "NOT_FOUND"), path


# ---------------------------------------------------------------- photos

def test_a_photo_is_stored_and_read(client, app):
    im = look(client, 1)
    r = im["recognition"]
    assert (r["number"], r["valid"], r["trusted"], r["vehicle_kind"], r["problems"]) == ("MH12AB1234", True, True, "truck", [])
    assert client.get(f"/api/images/{im['id']}/verify").json() == {"ok": True}
    thumb = client.get(f"/api/images/{im['id']}/file?thumb=true")
    assert thumb.headers["content-type"] == "image/jpeg"


@pytest.mark.parametrize("args,expected", [((0,), ["no_plate"]), ((4,), ["bad_number"]), ((1, 1, True, False), ["no_vehicle"])])
def test_problems_with_a_photo_are_reported(client, args, expected):
    assert look(client, *args)["recognition"]["problems"] == expected


def test_a_covered_camera_is_noticed():
    import numpy as np

    from src.api.ai import problems

    assert "blocked" in problems(np.full((400, 400, 3), 90, np.uint8), "", False, False)
    dark = np.random.default_rng(0).integers(0, 45, (400, 400, 3), np.uint8)
    assert "too_dark" in problems(dark, "MH12AB1234", True, True)


def test_files_that_are_not_photos(client):
    def send(data, name="a.jpg"):
        return code(client.post("/api/images", files={"file": (name, data, "image/jpeg")}))

    gif = io.BytesIO()
    Pil.new("RGB", (100, 100)).save(gif, "GIF")
    assert send(b"") == (422, "EMPTY_FILE")
    assert send(b"hello") == (422, "NOT_A_PHOTO")
    assert send(gif.getvalue()) == (422, "NOT_A_PHOTO")
    assert send(png()[:2000]) == (422, "NOT_A_PHOTO")            # cut short
    assert send(png(size=(40, 40))) == (422, "BAD_SIZE")
    assert send(png() + b"\0" * (2 * 2**20)) == (413, "TOO_LARGE")
    assert send(png() + b"\0" * (4 * 2**20)) == (413, "TOO_LARGE")    # refused before it is read
    assert client.get("/api/images").json()["total"] == 0


def test_a_picture_that_would_fill_the_memory_is_refused(client):
    buf = io.BytesIO()
    Pil.new("1", (30000, 30000)).save(buf, "PNG")       # a small file, 900 million pixels
    assert len(buf.getvalue()) < 2**20
    assert code(client.post("/api/images", files={"file": ("a.png", buf.getvalue(), "image/png")})) == (422, "BAD_SIZE")


def test_a_photo_is_kept_when_the_models_fail(client, app, monkeypatch):
    data = png(1)
    with monkeypatch.context() as m:
        m.setattr(app.state.ai._matcher, "look", lambda image: 1 / 0)
        r = client.post("/api/anpr/recognize", files={"file": ("a.png", data, "image/png")})
    assert code(r) == (500, "RECOGNITION_FAILED")
    again = client.post(f"/api/images/{r.json()['image_id']}/recognize")
    assert again.status_code == 200 and again.json()["recognition"]["number"] == "MH12AB1234"


@pytest.mark.parametrize("error,expected", [(RuntimeError("CUDA out of memory"), (503, "GPU_FULL")), (type("OcrError", (Exception,), {})("x"), (503, "READER_FAILED"))])
def test_model_failures_have_their_own_codes(client, app, monkeypatch, error, expected):
    def broken(image):
        raise error

    monkeypatch.setattr(app.state.ai._matcher, "look", broken)
    assert code(client.post("/api/anpr/recognize", files={"file": ("a.png", png(), "image/png")})) == expected


def test_too_many_photos_at_once(client, app, monkeypatch):
    monkeypatch.setattr(app.state.ai, "_max", 0)
    assert code(client.post("/api/anpr/recognize", files={"file": ("a.png", png(), "image/png")})) == (503, "BUSY")


def test_a_photo_that_takes_too_long(client, app, monkeypatch):
    monkeypatch.setattr(app.state.ai, "_timeout", 0.1)
    monkeypatch.setattr(app.state.ai._matcher, "look", lambda image: time.sleep(0.6))
    assert code(client.post("/api/anpr/recognize", files={"file": ("a.png", png(), "image/png")})) == (504, "TOO_SLOW")
    time.sleep(0.8)
    assert app.state.ai._waiting == 0


def test_a_changed_file_is_noticed(client, app):
    im = look(client)
    with session() as s:
        path = app.state.settings.images / s.get(Image, im["id"]).path
    path.write_bytes(path.read_bytes() + b"x")
    assert client.get(f"/api/images/{im['id']}/verify").json() == {"ok": False}
    path.unlink()
    assert code(client.get(f"/api/images/{im['id']}/file")) == (410, "FILE_MISSING")


def test_deleting_a_photo(client, app):
    im, used = look(client), look(client)
    first(client, image=used["id"])
    assert code(client.delete(f"/api/images/{used['id']}")) == (409, "IN_USE")
    assert client.delete(f"/api/images/{im['id']}").status_code == 204
    assert len([p for p in app.state.settings.images.rglob("*.png")]) == 1


def test_conditions(client):
    im = look(client)
    r = client.put(f"/api/images/{im['id']}/conditions", json={"light": "night", "movement": "slow"})
    assert r.json()["conditions"] == {"light": "night", "movement": "slow"}
    assert client.put(f"/api/images/{im['id']}/conditions", json={"light": "purple"}).status_code == 422


def test_photo_list_can_be_narrowed(client):
    a, b = look(client, 1), look(client, 3)
    client.post("/api/ground-truth/image", json={"image_id": a["id"], "number": "MH12AB1234"})
    ids = lambda **q: [i["id"] for i in client.get("/api/images", params=q).json()["items"]]
    assert ids() == [b["id"], a["id"]] and ids(checked=True) == [a["id"]] and ids(checked=False) == [b["id"]]
    assert ids(q="ka05") == [b["id"]] and ids(day=str(now().date())) == [b["id"], a["id"]] and ids(day="2020-01-01") == []


# ---------------------------------------------------------------- weighing

def test_a_whole_visit(client):
    v = vehicle(client)
    one = look(client, 1)
    assert one["vehicle"]["id"] == v["id"] and one["open_transaction"] is None
    t = first(client, image=one["id"], weight="18250.5")
    assert (t["status"], t["vehicle_id"], t["images"][0]["stage"]) == ("OPEN", v["id"], "FIRST")
    two = look(client, 1)
    assert two["open_transaction"] == t["id"]
    top = client.get(f"/api/images/{two['id']}/candidates").json()[0]
    assert (top["transaction"]["id"], top["decision"]) == (t["id"], "SAME")
    m = client.post(f"/api/transactions/{t['id']}/compare", json={"image_id": two["id"]}).json()
    assert (m["decision"], m["first_image_id"], m["second_image_id"]) == ("SAME", one["id"], two["id"])
    done = client.post(f"/api/transactions/{t['id']}/second-weight", json={"image_id": two["id"], "weight": "7100"}).json()
    assert (done["status"], Decimal(done["net_weight"]), len(done["images"]), len(done["matches"])) == ("COMPLETED", Decimal("11150.5"), 2, 1)
    assert client.get("/api/vehicles").json()["items"][0]["visits"] == 1


def test_a_different_vehicle_is_stopped(client):
    t = first(client, image=look(client, 1)["id"])
    other = look(client, 3, 2)
    send = lambda **kw: client.post(f"/api/transactions/{t['id']}/second-weight", json={"image_id": other["id"], "weight": "7000", **kw})
    assert code(send()) == (409, "NEEDS_CHECK")
    m = client.get(f"/api/transactions/{t['id']}").json()["matches"][0]
    assert m["decision"] == "DIFFERENT" and m["fraud_alert"]
    assert code(send(same=False)) == (409, "DIFFERENT_VEHICLE")
    t2 = client.get(f"/api/transactions/{t['id']}").json()
    assert t2["status"] == "OPEN" and t2["second_weight"] is None and t2["matches"][0]["truth_same"] is False
    assert send(same=True).json()["status"] == "COMPLETED"          # the operator has the last word


@pytest.mark.parametrize("second,decision", [((0, 1), "SAME"), ((0, 2), "DIFFERENT"), ((0, 3), "REVIEW"), ((2, 1), "REVIEW"), ((0, 1, True, False), "REVIEW")])
def test_the_operator_decides_unless_the_numbers_match(client, second, decision):
    """Looks alone are never enough: two lorries of one model look the same."""
    t = first(client, image=look(client, 1)["id"])
    photo = look(client, *second)
    send = lambda **kw: client.post(f"/api/transactions/{t['id']}/second-weight", json={"image_id": photo["id"], "weight": "7000", **kw})
    assert code(send()) == (409, "NEEDS_CHECK")
    m = client.get(f"/api/transactions/{t['id']}").json()["matches"][0]
    assert m["decision"] == decision and not m["fraud_alert"]
    assert send(same=True).status_code == 200


def test_a_swapped_plate_needs_the_operator(client):
    t = first(client, image=look(client, 1, 1)["id"])
    photo = look(client, 1, 2)      # the same number on a vehicle that looks different
    r = client.post(f"/api/transactions/{t['id']}/second-weight", json={"image_id": photo["id"], "weight": "7000"})
    assert code(r) == (409, "NEEDS_CHECK")
    assert "swapped" in client.get(f"/api/transactions/{t['id']}").json()["matches"][0]["warning"]


def test_second_weight_needs_a_photo_and_an_open_visit(client):
    one = look(client)
    t = first(client, image=one["id"])
    url = f"/api/transactions/{t['id']}/second-weight"
    assert code(client.post(url, json={"weight": "1"})) == (422, "NO_PHOTO")
    assert code(client.post(url, json={"weight": "1", "image_id": one["id"]})) == (409, "PHOTO_USED")
    two = look(client)
    assert client.post(url, json={"weight": "7000", "image_id": two["id"]}).status_code == 200
    assert code(client.post(url, json={"weight": "7000", "image_id": look(client)["id"]})) == (409, "NOT_OPEN")


def test_a_photo_belongs_to_one_visit(client):
    one = look(client)
    first(client, image=one["id"])
    r = client.post("/api/transactions", json={"number": "KA05XY9999", "first": {"image_id": one["id"], "weight": 1}})
    assert code(r) == (409, "PHOTO_USED")
    assert client.get("/api/transactions").json()["total"] == 1         # nothing half saved


def test_a_vehicle_waits_once(client):
    t = first(client)
    r = client.post("/api/transactions", json={"number": "mh12 ab1234"})
    assert code(r) == (409, "ALREADY_OPEN") and r.json()["transaction_id"] == t["id"]


def test_first_weight_later(client):
    t = client.post("/api/transactions", json={"number": "MH12AB1234"}).json()
    assert code(client.post(f"/api/transactions/{t['id']}/second-weight", json={"weight": 5})) == (409, "NO_FIRST_WEIGHT")
    url = f"/api/transactions/{t['id']}/first-weight"
    assert client.post(url, json={"weight": "900", "image_id": look(client)["id"]}).json()["first_weight"] == "900.0"
    assert code(client.post(url, json={"weight": "901"})) == (409, "ALREADY_WEIGHED")


@pytest.mark.parametrize("weight", [0, -1, 200001, "abc", "1.23", None])
def test_impossible_weights(client, weight):
    assert client.post("/api/transactions", json={"number": "MH12AB1234", "first": {"weight": weight}}).status_code == 422


def test_editing_and_cancelling(client):
    t = first(client)
    url = f"/api/transactions/{t['id']}"
    body = {"number": t["number"], "first_weight": "18000", "version": t["version"]}
    assert code(client.delete(url)) == (409, "NOT_CANCELLED")
    t = client.put(url, json=body | {"second_weight": "8000"}).json()
    assert (t["status"], t["net_weight"]) == ("COMPLETED", "10000.0")
    assert code(client.put(url, json=body)) == (409, "CONFLICT")
    body["version"] = t["version"]
    assert code(client.put(url, json=body | {"first_weight": None, "second_weight": "8000"})) == (422, "NO_FIRST_WEIGHT")
    t = client.put(url, json=body | {"cancelled": True}).json()
    assert t["status"] == "CANCELLED"
    first(client)       # the vehicle can now come again
    assert code(client.put(url, json=body | {"version": t["version"]})) == (409, "ALREADY_OPEN")        # so this one cannot be restored
    assert client.delete(url).status_code == 204


def test_deleting_a_transaction_keeps_its_photos_and_results(client):
    t = first(client, image=look(client)["id"])
    client.post(f"/api/transactions/{t['id']}/second-weight", json={"image_id": look(client)["id"], "weight": 1})
    t = client.get(f"/api/transactions/{t['id']}").json()
    client.put(f"/api/transactions/{t['id']}", json={"number": t["number"], "cancelled": True, "version": t["version"]})
    assert client.delete(f"/api/transactions/{t['id']}").status_code == 204
    assert client.get("/api/images").json()["total"] == 2 and client.get("/api/matches").json()["total"] == 1


def test_a_vehicle_added_later_gets_its_visits(client):
    first(client)
    v = vehicle(client)
    assert client.get("/api/transactions", params={"vehicle": v["id"]}).json()["total"] == 1
    assert code(client.delete(f"/api/vehicles/{v['id']}")) == (409, "IN_USE")


def test_candidates_are_ranked(client):
    first(client, "KA05XY9999", look(client, 3, 2)["id"])
    same = first(client, "MH12AB1234", look(client, 1, 1)["id"])
    first(client, "GJ01CD5678")      # no photo
    got = client.get(f"/api/images/{look(client, 1, 1)['id']}/candidates").json()
    assert got[0]["transaction"]["id"] == same["id"] and len(got) == 3
    # A number the system misread at first, but the operator corrected
    fixed = first(client, "MH12AB1235", look(client, 0, 2)["id"])
    assert client.get(f"/api/images/{look(client, 2, 1)['id']}/candidates").json()[0]["transaction"]["id"] == fixed["id"]


# ---------------------------------------------------------------- comparison

def test_a_pair_is_compared_once(client):
    a, b = look(client), look(client)
    body = {"first_image_id": a["id"], "second_image_id": b["id"]}
    m = client.post("/api/compare", json=body).json()
    again = client.post("/api/compare", json={"first_image_id": b["id"], "second_image_id": a["id"]}).json()
    assert m["id"] == again["id"] and client.get("/api/matches").json()["total"] == 1
    assert code(client.post("/api/compare", json={"first_image_id": a["id"], "second_image_id": a["id"]})) == (422, "SAME_PHOTO")


def test_a_photo_stored_without_reading_can_be_compared(client):
    a = client.post("/api/images", files={"file": ("a.png", png(1), "image/png")}).json()
    assert a["recognition"] is None
    m = client.post("/api/compare", json={"first_image_id": a["id"], "second_image_id": look(client, 1)["id"]}).json()
    assert m["decision"] == "SAME" and m["first_image"]["recognition"]["number"] == "MH12AB1234"


def test_results_from_another_model_are_not_mixed(client, app):
    a = look(client, 0, 1)
    app.state.ai.model = "fake_v2"      # as after an update
    b = look(client, 0, 1)
    m = client.post("/api/compare", json={"first_image_id": a["id"], "second_image_id": b["id"]}).json()
    assert m["visual_similarity"] == 1.0        # the first photo was looked at again


# ---------------------------------------------------------------- cameras

def test_cameras(client):
    assert client.get("/api/cameras").json() == {"cameras": ["Front", "Broken"]}
    assert client.get("/api/cameras/0/frame").headers["content-type"] == "image/jpeg"
    im = client.post("/api/cameras/0/capture?stage=FIRST").json()
    assert im["source"] == "Front" and im["stage"] == "FIRST" and im["recognition"] is not None
    r = client.post("/api/cameras/1/capture")
    assert code(r) == (503, "CAMERA_OFFLINE") and "secret" not in r.text
    assert code(client.post("/api/cameras/7/capture")) == (404, "NOT_FOUND")


def test_a_video_camera(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from src.api import cameras
    from src.api.errors import AppError
    from src.config import Camera

    path = str(tmp_path / "a.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(10):
        out.write(np.full((240, 320, 3), 25 * i, np.uint8))
    out.release()
    feed = cameras.Feed(Camera("Video", path))
    seen = {int(feed.frame().mean()) // 25 for _ in range(14)}     # longer than the video, so it has to start again
    assert len(seen) > 5
    monkeypatch.setattr(cameras, "IDLE_S", 0)                       # nobody is watching any more
    feed._thread.join(5)
    assert not feed._thread.is_alive()
    monkeypatch.setattr(cameras, "IDLE_S", 30)
    assert feed.frame().shape == (240, 320, 3)                      # and it starts again when someone is
    gone = cameras.Feed(Camera("Gone", "rtsp://127.0.0.1:1/x"), wait=3)
    with pytest.raises(AppError):
        gone.frame()
    for f in (feed, gone):
        f.close()
        assert not f._thread.is_alive()


# ---------------------------------------------------------------- accuracy

def checked(client, number: int, actual: str, sure=True, light="", kind="", readable=True, vehicle_seen=True):
    im = look(client, number, 1, sure, vehicle_seen)
    if light:
        client.put(f"/api/images/{im['id']}/conditions", json={"light": light})
    r = client.post("/api/ground-truth/image", json={"image_id": im["id"], "number": actual, "kind": kind, "readable": readable})
    assert r.status_code == 200, r.text
    return im


def today():
    with session() as s:
        return stats.collect(s, midnight(now().date()), midnight(now().date() + dt.timedelta(1)))


def test_number_accuracy(client):
    checked(client, 1, "mh 12 ab 1234", light="day")                  # right
    checked(client, 2, "MH12AB1234", light="night")                  # one wrong of ten, and the system was sure
    checked(client, 0, "MH12AB1234", light="night")                  # nothing read: ten wrong
    checked(client, 3, "KA05XY9999", sure=False, light="day")        # right, but not sure
    checked(client, 4, "", readable=False)                           # does not count
    look(client, 1)                                                  # nor does this: nobody checked it
    n = today()["number"]
    assert (n["photos"], n["checked"], n["unreadable"]) == (6, 5, 1)
    assert (n["exact"]["right"], n["exact"]["of"]) == (2, 4)
    assert n["characters"] == pytest.approx(1 - 11 / 40)
    assert (n["trusted"]["right"], n["trusted"]["of"]) == (1, 2)
    assert [(x["name"], x["right"], x["of"]) for x in n["by"]] == [("day", 2, 2), ("night", 0, 2)]
    assert [(e["actual"], e["read"]) for e in n["errors"]] == [("MH12AB1234", "MH12AB1235"), ("MH12AB1234", "")]


def test_vehicle_accuracy(client):
    checked(client, 1, "MH12AB1234", kind="truck")                       # right
    checked(client, 1, "MH12AB1234", kind="car")                         # found, wrong type
    checked(client, 1, "MH12AB1234", kind="truck", vehicle_seen=False)   # missed
    checked(client, 1, "MH12AB1234", kind="tractor")                     # the system cannot tell tractors, so finding it is enough
    checked(client, 1, "MH12AB1234", kind="none")                        # nothing there
    v = today()["vehicle"]
    assert (v["found"]["right"], v["found"]["of"]) == (3, 4) and (v["kind"]["right"], v["kind"]["of"]) == (1, 3)
    assert (v["false_alarms"]["right"], v["false_alarms"]["of"]) == (1, 1) and len(v["errors"]) == 2


def test_comparison_accuracy(client):
    def pair(a, b, same):
        x, y = look(client, *a), look(client, *b)
        m = client.post("/api/compare", json={"first_image_id": x["id"], "second_image_id": y["id"]}).json()
        if same is not None:
            assert client.post("/api/ground-truth/match", json={"match_id": m["id"], "same": same}).status_code == 200
        return m["decision"]

    assert pair((1, 1), (1, 1), True) == "SAME"             # right
    assert pair((1, 1), (3, 2), False) == "DIFFERENT"       # right
    assert pair((0, 1), (0, 1), False) == "SAME"            # wrongly accepted
    assert pair((0, 1), (0, 2), True) == "DIFFERENT"        # wrongly rejected
    assert pair((0, 1), (0, 3), True) == "REVIEW"
    assert pair((1, 1), (1, 1), None) == "SAME"             # not checked
    c = today()["compare"]
    assert (c["total"], c["checked"], c["really_same"], c["really_different"]) == (6, 5, 3, 2)
    assert (c["tp"], c["fn"], c["fp"], c["tn"], c["review_same"], c["review_different"]) == (1, 1, 1, 1, 1, 0)
    assert c["accuracy"]["rate"] == 0.5 and c["far"]["rate"] == 0.5 and c["frr"]["rate"] == pytest.approx(1 / 3)
    assert len(c["errors"]) == 2


def test_the_actual_number_can_be_corrected(client):
    im = checked(client, 1, "MH12AB1239")
    assert today()["number"]["exact"]["right"] == 0
    client.post("/api/ground-truth/image", json={"image_id": im["id"], "number": "MH12AB1234"})
    assert today()["number"]["exact"]["right"] == 1
    assert code(client.post("/api/ground-truth/image", json={"image_id": im["id"], "number": " "})) == (422, "NO_NUMBER")


def test_interval():
    assert stats.interval(0, 0) is None
    low, high = stats.interval(10, 10)
    assert high == 1 and 0.69 < low < 0.75      # ten out of ten is not proof of 100%
    low, high = stats.interval(90, 100)
    assert 0.82 < low < 0.84 and 0.94 < high < 0.95


def test_uptime_counts_working_hours_only(client):
    day = now().date() - dt.timedelta(3)
    with session() as s:
        for m in [*range(0, 60), *range(90, 100)]:      # out for half an hour
            s.add(Heartbeat(minute=midnight(day) + dt.timedelta(hours=8, minutes=m), gpu_mb=3000))
        s.commit()
        up = stats.collect(s, midnight(day), midnight(day + dt.timedelta(1)))["uptime"]
    assert (up["minutes"], up["span"], up["rate"]) == (70, 100, 0.7)


def test_the_seven_days(client):
    assert client.get("/api/test").json()["start"] is None
    start = now().date() - dt.timedelta(2)
    client.put("/api/test/dates", json={"start": str(start)})
    look(client)
    t = client.get("/api/test").json()
    assert t["day"] == 3 and len(t["days"]) == 7
    assert [d["stats"] is not None for d in t["days"]] == [True] * 3 + [False] * 4
    assert [d["stats"]["work"]["photos"] for d in t["days"][:3]] == [0, 0, 1] and t["total"]["work"]["photos"] == 1
    for ago, day in ((-1, 0), (0, 1), (6, 7), (30, 8)):
        client.put("/api/test/dates", json={"start": str(now().date() - dt.timedelta(ago))})
        assert client.get("/api/summary").json()["day"] == day


# ---------------------------------------------------------------- reports

@pytest.mark.parametrize("kind", ["recognition", "comparison", "number", "crud", "final", "daily"])
def test_reports_on_an_empty_test(client, app, kind, monkeypatch):
    """With nothing checked, a report says so instead of failing."""
    from src.reports import document

    monkeypatch.setattr(document, "_pdf", lambda r, path: path.write_text(document._html(r)))
    assert code(client.post("/api/reports", json={"kind": kind, "day": str(now().date())})) == (409, "NO_TEST")
    client.put("/api/test/dates", json={"start": str(now().date())})
    r = client.post("/api/reports", json={"kind": kind, "day": str(now().date())})
    assert r.status_code == 201, r.text
    assert {f.rsplit(".", 1)[1] for f in r.json()["files"]} == {"docx", "pdf"}


def test_a_full_report(client):
    from docx import Document

    for light in ("day", "night"):
        checked(client, 1, "MH12AB1234", light=light, kind="truck")
        checked(client, 2, "MH12AB1234", light=light, kind="car")
    a, b = look(client, 1), look(client, 0, 1)
    m = client.post("/api/compare", json={"first_image_id": a["id"], "second_image_id": b["id"]}).json()
    client.post("/api/ground-truth/match", json={"match_id": m["id"], "same": False})
    client.post("/api/crud-test")
    client.put("/api/test/dates", json={"start": str(now().date())})
    r = client.post("/api/reports", json={"kind": "final"})
    assert r.status_code == 201, r.text
    files = {f.rsplit(".", 1)[1]: client.get(f"/api/reports/{f}") for f in r.json()["files"]}
    assert files["pdf"].content.startswith(b"%PDF")
    doc = Document(io.BytesIO(files["docx"].content))
    words = "\n".join(p.text for p in doc.paragraphs) + "\n".join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    for expected in ("Image recognition accuracy", "Image comparison results", "Vehicle number recognition accuracy", "CRUD functionality testing", "2 of 4 (50.0%)", "Demonstration", "CC BY 4.0"):
        assert expected in words, expected
    assert [f["name"] for f in client.get("/api/reports").json()]


def test_only_reports_can_be_fetched(client, app):
    (app.state.settings.reports).mkdir(parents=True, exist_ok=True)
    (app.state.settings.reports.parent / "secret.pdf").write_text("x")
    for name in ("..%2Fsecret.pdf", "%2e%2e%2fsecret.pdf", "nothing.pdf", "x.txt"):
        assert client.get(f"/api/reports/{name}").status_code == 404, name


def test_a_record_cannot_put_code_into_a_report():
    from src.reports.document import Report, _html

    r = Report("<b>x</b>", [("a", "<script>")], "<i>")
    r.table(["<th>"], [["<img src=x>"]])
    r.text("<script>alert(1)</script>")
    page = _html(r)
    assert "<script>" not in page and "<img src=x>" not in page and "&lt;script&gt;" in page


# ---------------------------------------------------------------- health

def test_health_and_metrics(anyone):
    h = anyone.get("/health")
    assert h.status_code == 200 and h.json()["models"] == "ready" and h.json()["database"] == "ok"
    anyone.get("/api/vehicles")
    m = anyone.get("/metrics").text
    assert 'vrs_requests_total{status="401"} 1' in m and "vrs_models_ready 1" in m


def test_while_the_models_load(app):
    from fastapi.testclient import TestClient

    from src.api.ai import Recogniser

    app.state.ai = Recogniser(load=FakeMatcher)        # never started
    app.state.ai.state = "loading"
    c = TestClient(app, cookies={app.state.auth.name: app.state.auth.cookie("Asha")})
    assert code(c.post("/api/anpr/recognize", files={"file": ("a.png", png(), "image/png")})) == (503, "MODELS_LOADING")
    assert c.get("/api/vehicles").status_code == 200        # records still work


def test_when_the_models_do_not_load():
    from src.api.ai import Recogniser

    ai = Recogniser(load=lambda: 1 / 0)
    ai.start()
    assert not ai.wait(5) and ai.state == "failed" and "ZeroDivisionError" in ai.error


def test_when_the_database_is_down(client, app, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    import src.api.common as common

    dead = create_engine("postgresql+psycopg://vrs:x@127.0.0.1:1/vrs", connect_args={"connect_timeout": 1})
    monkeypatch.setattr(common, "session", lambda: Session(dead))
    r = client.get("/api/vehicles")
    assert code(r) == (503, "DATABASE_DOWN") and "127.0.0.1" not in r.text


def test_requests_are_logged(client):
    client.get("/api/vehicles/123")
    time.sleep(1.5)
    with session() as s:
        row = s.scalars(select(RequestLog).order_by(RequestLog.id.desc()).where(RequestLog.status == 404)).first()
    assert (row.route, row.code) == ("/api/vehicles/{key}", "NOT_FOUND")


def test_pages_are_served_safely(anyone):
    r = anyone.get("/")
    assert r.status_code == 200 and "Vehicle Recognition" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"] and r.headers["x-content-type-options"] == "nosniff"
    assert anyone.get("/static/js/main.js").status_code == 200
    assert anyone.get("/static/../app.py").status_code == 404
