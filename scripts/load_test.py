"""Load test. Run in `vrs-alt`, against the demonstration copy:   scripts/start.sh --demo

    ~/miniforge3/envs/vrs-alt/bin/locust -f scripts/load_test.py --headless -u 10 -r 2 -t 60s --host http://localhost:8771

Ten operators is far more than a weighbridge has. Adds photos and vehicles, so it refuses to run on the real system.
"""
from __future__ import annotations

import random
import secrets
from pathlib import Path

from locust import HttpUser, between, events, task
from locust.exception import StopUser

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = [p.read_bytes() for p in sorted((ROOT / "data/processed/npds_yolo/images/test").glob("*.jpg"))[:60]]


@events.test_start.add_listener
def only_the_demo(environment, **_):
    if ":8771" not in (environment.host or ""):
        raise SystemExit("This adds made-up records. Run it on the demonstration copy: --host http://localhost:8771")


class Operator(HttpUser):
    wait_time = between(0.5, 2)

    def on_start(self):
        r = self.client.post("/api/sign-up", json={"username": f"load-{(tag := secrets.token_hex(4))}", "name": f"Load test {tag}", "password": secrets.token_hex(16)})
        if r.status_code != 201:
            raise StopUser
        self.made: list[int] = []

    @task(4)
    def read_a_photo(self):
        self.client.post("/api/anpr/recognize", files={"file": ("a.jpg", random.choice(PHOTOS), "image/jpeg")}, name="read a photo")

    @task(5)
    def look_at_lists(self):
        self.client.get("/api/vehicles", params={"q": random.choice(["GJ", "MH", "18", ""])}, name="find vehicles")
        self.client.get("/api/transactions", name="list transactions")
        self.client.get("/api/summary", name="summary")

    @task(2)
    def add_change_delete(self):
        number = f"TEST{random.randint(100_000, 999_999)}"
        r = self.client.post("/api/vehicles", json={"number": number}, name="add a vehicle")
        if r.status_code != 201:
            return
        v = r.json()
        self.client.put(f"/api/vehicles/{v['id']}", json={"number": number, "owner": "x", "version": v["version"]}, name="change a vehicle")
        self.client.delete(f"/api/vehicles/{v['id']}", name="delete a vehicle")

    @task(1)
    def dashboard(self):
        self.client.get("/api/test", name="7-day dashboard")
