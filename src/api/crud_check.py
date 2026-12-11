"""The CRUD test: uses the application the way its screens do, and checks every answer.

It works on records of its own, whose numbers start with TEST, and removes them at the end.
"""
from __future__ import annotations

import hashlib
import io
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import numpy as np
from PIL import Image as Pil

SLOW_MS = 300       # a record should open, save or be found within this
_running = threading.Lock()


def _photo() -> bytes:
    noise = np.random.default_rng().integers(0, 255, (240, 320, 3), np.uint8)
    buf = io.BytesIO()
    Pil.fromarray(noise).save(buf, "PNG")
    return buf.getvalue()


class _Run:
    def __init__(self, client) -> None:
        self.c, self.checks, self.times = client, [], []
        self.vehicles: list[int] = []
        self.photos: list[int] = []
        self.visits: list[int] = []
        self._used = random.sample(range(100_000, 1_000_000), 200)

    def number(self) -> str:
        return f"TEST{self._used.pop()}"

    def call(self, method: str, path: str, **kw):
        start = time.perf_counter()
        r = self.c.request(method, path, **kw)
        self.times.append((method, (time.perf_counter() - start) * 1000))
        return r

    def check(self, area: str, name: str, fn: Callable[[], object]) -> None:
        """`fn` raises if something is wrong. What it returns is shown next to the result."""
        start = time.perf_counter()
        try:
            detail, ok = str(fn() or ""), True
        except Exception as e:
            detail, ok = (str(e) or type(e).__name__)[:300], False
        self.checks.append({"area": area, "name": name, "passed": ok, "ms": round((time.perf_counter() - start) * 1000), "detail": detail})

    def vehicle(self, **kw) -> dict:
        r = self.call("POST", "/api/vehicles", json={"number": self.number(), **kw})
        _want(r, 201)
        self.vehicles.append(r.json()["id"])
        return r.json()

    def photo(self, data: bytes) -> dict:
        r = self.call("POST", "/api/images", files={"file": ("test.png", data, "image/png")})
        _want(r, 201)
        self.photos.append(r.json()["id"])
        return r.json()

    def visit(self, number: str) -> dict:
        r = self.call("POST", "/api/transactions", json={"number": number, "first": {"weight": "18250.5"}})
        _want(r, 201)
        self.visits.append(r.json()["id"])
        return r.json()

    def cancel(self, key: int) -> None:
        t = self.call("GET", f"/api/transactions/{key}").json()
        keep = {k: t[k] for k in ("number", "material", "notes", "first_weight", "second_weight", "version")}
        _want(self.call("PUT", f"/api/transactions/{key}", json=keep | {"cancelled": True}), 200)

    def clean(self) -> None:
        for key in self.visits:
            if self.c.get(f"/api/transactions/{key}").status_code == 200:
                self.cancel(key)
                self.c.delete(f"/api/transactions/{key}")
        for key in self.photos:
            self.c.delete(f"/api/images/{key}")
        for key in self.vehicles:
            self.c.delete(f"/api/vehicles/{key}")


def _want(r, status: int, code: str = "") -> None:
    got = r.json().get("code", "") if r.status_code >= 400 and "json" in r.headers.get("content-type", "") else ""
    if r.status_code != status or (code and got != code):
        raise AssertionError(f"expected {status} {code}, got {r.status_code} {got}".replace("  ", " "))


def _same(got, want, what: str) -> None:
    if got != want:
        raise AssertionError(f"{what}: expected {want!r}, got {got!r}")


def run(client) -> list[dict]:
    """`client` is signed in. Returns one entry per check."""
    if not _running.acquire(blocking=False):
        raise RuntimeError("the CRUD test is already running")
    t = _Run(client)
    try:
        _vehicles(t)
        _photos(t)
        _transactions(t)
        _accuracy(t)
        _speed(t)
        return t.checks
    finally:
        try:
            t.clean()
        finally:
            _running.release()


def _vehicles(t: _Run) -> None:
    area, box = "Vehicle master", {}

    def create():
        box["v"] = t.vehicle(kind="truck", owner="Test Owner", phone="+91 98765 43210")

    def read():
        _same(t.call("GET", f"/api/vehicles/{box['v']['id']}").json(), box["v"], "record")

    def find():
        items = t.call("GET", "/api/vehicles", params={"q": box["v"]["number"].lower()}).json()["items"]
        _same([v["id"] for v in items], [box["v"]["id"]], "search result")

    def update():
        v = box["v"]
        body = {k: v[k] for k in ("number", "kind", "owner", "transporter", "phone", "colour", "notes", "version")}
        box["old"] = dict(body)
        _want(t.call("PUT", f"/api/vehicles/{v['id']}", json=body | {"owner": "New Owner", "kind": "tractor"}), 200)
        got = t.call("GET", f"/api/vehicles/{v['id']}").json()
        _same((got["owner"], got["kind"], got["phone"]), ("New Owner", "tractor", v["phone"]), "record after the change")

    def delete():
        key = box["v"]["id"]
        _want(t.call("DELETE", f"/api/vehicles/{key}"), 204)
        _want(t.call("GET", f"/api/vehicles/{key}"), 404)
        _want(t.call("DELETE", f"/api/vehicles/{key}"), 404)

    def together():
        v = t.vehicle()
        body = {"number": v["number"], "version": v["version"]}
        with ThreadPoolExecutor(6) as pool:
            got = list(pool.map(lambda i: t.c.put(f"/api/vehicles/{v['id']}", json=body | {"owner": f"Editor {i}"}).status_code, range(6)))
        _same((got.count(200), got.count(409)), (1, 5), "edits accepted and refused")
        return "6 edits at once: 1 saved, 5 asked to reload"

    t.check(area, "Create a vehicle", create)
    t.check(area, "Read it back", read)
    t.check(area, "Find it by number", find)
    t.check(area, "Update it", update)
    t.check(area, "Refuse an edit made on an out-of-date copy",
            lambda: _want(t.call("PUT", f"/api/vehicles/{box['v']['id']}", json=box["old"]), 409, "CONFLICT"))
    t.check(area, "Refuse the same number twice", lambda: _want(t.call("POST", "/api/vehicles", json={"number": box["v"]["number"]}), 409, "DUPLICATE"))
    t.check(area, "Refuse a number that is not one", lambda: _want(t.call("POST", "/api/vehicles", json={"number": "??"}), 422))
    t.check(area, "Delete it", delete)
    t.check(area, "Keep edits by several people apart", together)


def _photos(t: _Run) -> None:
    area, data, box = "Photo upload and storage", _photo(), {}

    def create():
        box["p"] = t.photo(data)
        _same(box["p"]["sha256"], hashlib.sha256(data).hexdigest(), "checksum")

    def read():
        r = t.call("GET", f"/api/images/{box['p']['id']}/file")
        _want(r, 200)
        if r.content != data:
            raise AssertionError("the stored photo is not the one that was uploaded")
        return f"{len(data) / 1024:.0f} KB, every byte the same"

    def update():
        _want(t.call("PUT", f"/api/images/{box['p']['id']}/conditions", json={"light": "night"}), 200)
        _same(t.call("GET", f"/api/images/{box['p']['id']}").json()["conditions"], {"light": "night"}, "conditions")

    def delete():
        key = box["p"]["id"]
        _want(t.call("DELETE", f"/api/images/{key}"), 204)
        _want(t.call("GET", f"/api/images/{key}/file"), 404)

    def bad(content: bytes, status: int):
        return lambda: _want(t.call("POST", "/api/images", files={"file": ("test.jpg", content, "image/jpeg")}), status)

    t.check(area, "Upload a photo", create)
    t.check(area, "Read it back unchanged", read)
    t.check(area, "Check the stored file", lambda: _same(t.call("GET", f"/api/images/{box['p']['id']}/verify").json(), {"ok": True}, "file check"))
    t.check(area, "Update its conditions", update)
    t.check(area, "Delete it", delete)
    t.check(area, "Refuse a file that is not a photo", bad(b"this is not a photo", 422))
    t.check(area, "Refuse a photo that is too large", bad(data + b"\0" * (16 * 1024 * 1024), 413))


def _transactions(t: _Run) -> None:
    area, box = "Transactions", {}

    def create():
        box["v"] = t.vehicle()
        box["t"] = t.visit(box["v"]["number"])
        _same((box["t"]["status"], box["t"]["vehicle_id"]), ("OPEN", box["v"]["id"]), "status and vehicle")

    def update():
        x = box["t"]
        body = {"number": x["number"], "material": "Sugarcane", "first_weight": "18250.5", "version": x["version"]}
        _want(t.call("PUT", f"/api/transactions/{x['id']}", json=body), 200)
        _same(t.call("GET", f"/api/transactions/{x['id']}").json()["material"], "Sugarcane", "material")

    def second():
        r = t.call("POST", f"/api/transactions/{box['t']['id']}/second-weight", json={"weight": "7100.3"})
        _want(r, 200)
        got = r.json()
        _same((got["status"], Decimal(got["net_weight"])), ("COMPLETED", Decimal("11150.2")), "status and net weight")
        return "18250.5 - 7100.3 = 11150.2 kg"

    def delete():
        key = box["t"]["id"]
        t.cancel(key)
        _want(t.call("DELETE", f"/api/transactions/{key}"), 204)
        _want(t.call("GET", f"/api/transactions/{key}"), 404)

    t.check(area, "Create a transaction with a first weight", create)
    t.check(area, "Refuse a second visit while one is open",
            lambda: _want(t.call("POST", "/api/transactions", json={"number": box["v"]["number"]}), 409, "ALREADY_OPEN"))
    t.check(area, "Update it", update)
    t.check(area, "Refuse a negative weight", lambda: _want(t.call("POST", f"/api/transactions/{box['t']['id']}/second-weight", json={"weight": -5}), 422))
    t.check(area, "Save the second weight and work out the net", second)
    t.check(area, "Refuse a third weight", lambda: _want(t.call("POST", f"/api/transactions/{box['t']['id']}/second-weight", json={"weight": 5000}), 409))
    t.check(area, "Refuse to delete a vehicle that has transactions", lambda: _want(t.call("DELETE", f"/api/vehicles/{box['v']['id']}"), 409, "IN_USE"))
    t.check(area, "Refuse to delete a finished transaction", lambda: _want(t.call("DELETE", f"/api/transactions/{box['t']['id']}"), 409, "NOT_CANCELLED"))
    t.check(area, "Cancel and delete it", delete)


def _accuracy(t: _Run) -> None:
    def fields():
        rng, wrong, n = random.Random(7), [], 0
        pieces = ["O'Brien & Sons", 'Shree "Ganesh" Roadlines', "श्री गणेश ट्रान्सपोर्ट", "100% <b>Sugar</b>", "Line one\nLine two", "Pune; DROP TABLE", "x" * 100]
        for _ in range(20):
            sent = {"kind": rng.choice(["truck", "bus", "car", "tractor"]), "owner": rng.choice(pieces), "transporter": rng.choice(pieces),
                    "phone": f"+91 {rng.randint(7 * 10**9, 10**10 - 1)}", "colour": rng.choice(["Red", "Blue", "निळा"]), "notes": rng.choice(pieces)}
            got = t.call("GET", f"/api/vehicles/{t.vehicle(**sent)['id']}").json()
            for k, v in sent.items():
                n += 1
                if got[k] != v:
                    wrong.append(k)
        if wrong:
            raise AssertionError(f"{len(wrong)} of {n} fields came back different: {sorted(set(wrong))}")
        return f"{n} of {n} fields came back exactly as entered"

    def weights():
        rng, n = random.Random(8), 10
        for _ in range(n):
            a, b = (Decimal(rng.randint(30_000, 500_000)) / 10 for _ in range(2))
            r = t.call("POST", "/api/transactions", json={"number": t.number(), "first": {"weight": str(a)}})
            t.visits.append(r.json()["id"])
            got = t.call("POST", f"/api/transactions/{t.visits[-1]}/second-weight", json={"weight": str(b)}).json()
            _same(Decimal(got["net_weight"]), abs(a - b), f"net of {a} and {b}")
        return f"{n} of {n} net weights are exact"

    t.check("Data accuracy", "Every field is stored as entered, Marathi included", fields)
    t.check("Data accuracy", "Net weights are exact", weights)


def _speed(t: _Run) -> None:
    def timed(methods: tuple[str, ...]):
        def go():
            ms = sorted(x for m, x in t.times if m in methods)
            p95 = ms[int(len(ms) * 0.95)]
            if p95 > SLOW_MS:
                raise AssertionError(f"95% took up to {p95:.0f} ms, over the limit of {SLOW_MS} ms")
            return f"typically {ms[len(ms) // 2]:.0f} ms, 95% within {p95:.0f} ms, over {len(ms)} requests"
        return go

    for _ in range(40):
        t.call("GET", "/api/vehicles", params={"q": "TEST"})
    t.check("Speed", "Saving records", timed(("POST", "PUT", "DELETE")))
    t.check("Speed", "Opening and finding records", timed(("GET",)))
