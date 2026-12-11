"""Rehearse the 7-day test with simulated data, in the demonstration database. Run in `vrs`.

    VRS_DB_NAME=vrs_demo python -I scripts/dry_run.py

Photos come from vehicles kept back from training the comparison, and go through the real application. Second-weight photos are altered to look like
another time of day or weather, and some show a different vehicle on purpose. Empties the demonstration database first.

The results show that the reports work. They do not say how accurate the system will be on site: the photos are mostly of
cars and buses, the weather is simulated, and the vehicles of each pair were picked because their numbers could be read.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from sqlalchemy import text  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.api.common import midnight, now  # noqa: E402
from src.config import settings  # noqa: E402
from src.db.models import Base  # noqa: E402
from src.db.session import engine  # noqa: E402
from src.matching.conditions import CONDITIONS  # noqa: E402

# How a second photo is altered, and what an operator would tag it as
LOOKS = {"same light": {"light": "day"}, "dusk": {"light": "evening"}, "night": {"light": "night"}, "harsh sun": {"light": "harsh sun"}, "rain": {"light": "rain"},
         "fog": {"light": "fog or dust"}, "motion blur": {"light": "day", "movement": "slow"}, "moved camera": {"light": "day", "angle": "angled"}}
PLAIN = {"light": "day", "angle": "straight", "movement": "stopped"}
VISITS, SINGLES, SWAPS = 22, 30, 3      # each day: weighings, loose photos, and weighings where another vehicle comes back
TIMES = {"images": ["created_at"], "recognitions": ["created_at"], "matches": ["created_at", "truth_at"], "image_truths": ["created_at"], "audit_log": ["at"],
         "request_log": ["at"], "crud_runs": ["at"], "transactions": ["created_at", "updated_at", "first_at", "second_at"], "vehicles": ["created_at", "updated_at"]}
rng = random.Random(2026)


def jpeg(image) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def load_pairs() -> list[list[dict]]:
    """Two photos of the same side of each vehicle."""
    groups = defaultdict(list)
    for r in json.loads((ROOT / "data/processed/vehicles/index.json").read_text()):
        if r["part"] == "test":
            groups[r["number"], r["view"], r["kind"]].append(r)
    seen, out = set(), []
    for (number, *_), rows in groups.items():
        if len(rows) > 1 and number not in seen:
            seen.add(number)
            out.append(rows[:2])
    rng.shuffle(out)
    return out


def load_singles() -> list[tuple[Path, str]]:
    """Test photos with one plate, whose number was read by eye."""
    folder = ROOT / "data/processed/labelling/test"
    tasks = defaultdict(list)
    for r in csv.DictReader((folder / "queue.csv").open(newline="")):
        tasks[r["photo"]].append(r["id"])
    truth = {r["id"]: r["text"] for r in csv.DictReader((folder / "claude.csv").open(newline="")) if r["status"] == "ok"}
    out = [(ROOT / photo, truth[ids[0]]) for photo, ids in tasks.items() if len(ids) == 1 and ids[0] in truth]
    rng.shuffle(out)
    return out


class Day:
    """One simulated day, run quickly and then moved to its date."""

    def __init__(self, client: TestClient) -> None:
        self.c = client

    def ok(self, r, *also: int):
        if r.status_code >= 400 and r.status_code not in also:
            raise RuntimeError(f"{r.request.method} {r.request.url.path}: {r.status_code} {r.text[:200]}")
        return r.json() if r.content else None

    def photo(self, data: bytes, tags: dict) -> dict:
        return self.ok(self.c.post("/api/anpr/recognize", files={"file": ("photo.jpg", data, "image/jpeg")}, data={"source": "upload", **tags}))

    def truth(self, image: dict, number: str, kind: str = "") -> None:
        self.ok(self.c.post("/api/ground-truth/image", json={"image_id": image["id"], "number": number, "kind": kind}))

    def first(self, row: dict) -> dict | None:
        image = cv2.imread(str(ROOT / "data/processed/npds_yolo/images" / row["split"] / row["image"]))
        shot = self.photo(jpeg(image), PLAIN)
        w = rng.randint(9000, 14000) if row["kind"] == "bus" else rng.randint(900, 2500)
        r = self.c.post("/api/transactions", json={"number": row["number"], "material": rng.choice(["Sugarcane", "Sand", "Cement", ""]), "first": {"image_id": shot["id"], "weight": w}})
        return {"t": self.ok(r), "w": w} if r.status_code == 201 else None

    def second(self, visit: dict, row: dict, same: bool) -> None:
        look = rng.choice(list(LOOKS))
        image = cv2.imread(str(ROOT / "data/processed/npds_yolo/images" / row["split"] / row["image"]))
        shot = self.photo(jpeg(CONDITIONS[look](image, tuple(row["vehicle"]))), {**PLAIN, **LOOKS[look]})
        self.truth(shot, row["number"], row["kind"])
        key = visit["t"]["id"]
        match = self.ok(self.c.post(f"/api/transactions/{key}/compare", json={"image_id": shot["id"]}))
        self.ok(self.c.post("/api/ground-truth/match", json={"match_id": match["id"], "same": same}))
        if same:
            self.ok(self.c.post(f"/api/transactions/{key}/second-weight", json={"image_id": shot["id"], "weight": round(visit["w"] * rng.uniform(1.1, 1.8)), "same": True}))
        else:
            t = self.ok(self.c.get(f"/api/transactions/{key}"))
            keep = {k: t[k] for k in ("number", "material", "first_weight", "second_weight", "version")}
            self.ok(self.c.put(f"/api/transactions/{key}", json=keep | {"cancelled": True, "notes": "Another vehicle came back"}))

    def single(self, path: Path, number: str) -> None:
        self.truth(self.photo(path.read_bytes(), PLAIN), number)


def main() -> int:
    cfg = settings()
    if cfg.database != "vrs_demo":
        raise SystemExit("This empties the database, so it only runs on the demonstration one. Set VRS_DB_NAME=vrs_demo")
    with engine().begin() as c:
        c.execute(text(f"TRUNCATE {', '.join(t.name for t in Base.metadata.sorted_tables if t.name != 'users')} RESTART IDENTITY CASCADE"))
    shutil.rmtree(cfg.images, ignore_errors=True)
    start = now().date() - dt.timedelta(7)
    pairs, singles = load_pairs(), load_singles()
    print(f"{len(pairs)} pairs of photos, {len(singles)} loose photos, from {start}")
    app = create_app(cfg)
    with TestClient(app, cookies={app.state.auth.name: app.state.auth.cookie("Operator")}) as client:
        if not app.state.ai.wait():
            raise SystemExit(f"the models did not load: {app.state.ai.error}")
        day = Day(client)
        day.ok(client.put("/api/test/dates", json={"start": start.isoformat()}))
        for i in range(7):
            began, waiting = now(), []
            todo = [pairs[(i * VISITS + k) % len(pairs)] for k in range(VISITS)]
            swap = set(rng.sample(range(VISITS), SWAPS))
            jobs: list[tuple] = [("first", k) for k in range(VISITS)] + [("single", k) for k in range(SINGLES)]
            rng.shuffle(jobs)
            for what, k in jobs:
                if what == "first":
                    if visit := day.first(todo[k][0]):
                        waiting.append((k, visit))
                elif (j := i * SINGLES + k) < len(singles):
                    day.single(*singles[j])
                # A vehicle comes back some time after its first weight.
                if len(waiting) > 4:
                    day_second(day, waiting.pop(0), todo, swap, pairs)
            while waiting:
                day_second(day, waiting.pop(0), todo, swap, pairs)
            if i < 3:
                for k in range(8):
                    n = todo[k][0]
                    day.ok(client.post("/api/vehicles", json={"number": n["number"], "kind": n["kind"], "owner": f"Demo Owner {i * 8 + k + 1}", "transporter": rng.choice(["Demo Roadways", "Demo Transport", ""])}), 409)
            if i in (0, 3, 6):
                got = day.ok(client.post("/api/crud-test"))
                print(f"  CRUD test: {got['passed']} passed, {got['failed']} failed")
            time.sleep(2)       # for the request log to be written
            move(began, start + dt.timedelta(i))
            print(f"day {i + 1} done in {(now() - began).total_seconds():.0f} s")
    return 0


def day_second(day: Day, item: tuple, todo: list, swap: set, pairs: list) -> None:
    k, visit = item
    if k in swap:
        other = rng.choice([p for p in pairs if p[0]["number"] != todo[k][0]["number"] and p[0]["kind"] == todo[k][0]["kind"] and p[0]["view"] == todo[k][0]["view"]])
        day.second(visit, other[1], False)
    else:
        day.second(visit, todo[k][1], True)


def move(began: dt.datetime, date: dt.date) -> None:
    """Move what was just recorded to a working day, from 8 in the morning to 6 in the evening."""
    opens, span = midnight(date) + dt.timedelta(hours=8), 10 * 3600
    took = (now() - began).total_seconds()
    with engine().begin() as c:
        for table, columns in TIMES.items():
            sets = ", ".join(f"{x} = CASE WHEN {x} >= :began THEN CAST(:opens AS timestamptz) + (extract(epoch FROM {x} - :began) * :k) * interval '1 second' ELSE {x} END" for x in columns)
            c.execute(text(f"UPDATE {table} SET {sets} WHERE {columns[0]} >= :began"), {"began": began, "opens": opens, "k": span / took})
        c.execute(text("DELETE FROM heartbeats WHERE minute >= :began"), {"began": began.replace(second=0, microsecond=0)})
        out = rng.sample(range(5, 590), rng.choice([0, 0, 4, 9]))        # minutes it was not running
        for m in range(600):
            if m not in out:
                c.execute(text("INSERT INTO heartbeats VALUES (:m, :g)"), {"m": opens + dt.timedelta(minutes=m), "g": rng.randint(2900, 3100)})


if __name__ == "__main__":
    raise SystemExit(main())
