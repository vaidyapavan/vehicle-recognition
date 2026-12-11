"""Label plates in the browser. Run scripts/prefill_labels.py first.

    python -I scripts/label_plates.py test

Open the link it prints. The page is served to this machine only, so forward the port if you are on another computer (VS
Code and Antigravity do that by themselves). The link holds a random key, because other people use this server.
Every answer is saved at once to data/processed/labelling/<name>/labels.csv. Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import hmac
import json
import secrets
import sys
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.anpr.labels import STATUSES, TAGS, Label, read_labels, read_tasks, write_labels  # noqa: E402
from src.anpr.plate_format import normalise  # noqa: E402

PAGE = ROOT / "src/anpr/static/label.html"
MAX_BODY = 4096


class Store:
    """The plates to label and the answers so far."""

    def __init__(self, folder: Path, who: str, other: str | None = None) -> None:
        self.folder, self.who = folder, who
        self.lock = threading.Lock()
        self.labels = read_labels(folder)
        tasks = read_tasks(folder)
        second = read_labels(folder, other) if other else {}
        # A person's time goes first to plates where two readings differ, then to those the second reader was unsure of.
        # Within each kind, the ones ANPR was least sure of come first.
        kind = {}
        for t in tasks:
            s = second.get(t.id)
            kind[t.id] = 1 if s is None else {"ok": 0 if s.text != t.prefill else 2, "unsure": 1}.get(s.status, 3)
            if s and s.text and s.text != t.prefill:
                t.note = f"Two readings differ: {t.prefill or 'nothing'} and {s.text}. {t.note}".strip()
        self.tasks = {t.id: t for t in sorted(tasks, key=lambda t: (kind[t.id], float(t.confidence)))}

    def listing(self) -> dict:
        with self.lock:
            return {"tags": TAGS, "tasks": [
                {"id": t.id, "prefill": t.prefill, "tags": t.tags, "note": t.note,
                 "label": asdict(self.labels[t.id]) if t.id in self.labels else None} for t in self.tasks.values()]}

    def save(self, msg: dict) -> Label:
        """Check and store one answer. Raises ValueError if it makes no sense."""
        pid, status, text, tags = (msg.get(k) for k in ("id", "status", "text", "tags"))
        if not all(isinstance(v, str) for v in (pid, status, text, tags)) or pid not in self.tasks or status not in STATUSES:
            raise ValueError("bad label")
        text = normalise(text)[:16] if status == "ok" else ""
        if status == "ok" and not text:
            raise ValueError("no number")
        label = Label(pid, status, text, ";".join(t for t in TAGS if t in tags.split(";")), self.who,
                      datetime.datetime.now().isoformat(timespec="seconds"))
        with self.lock:
            new = {**self.labels, pid: label}
            write_labels(self.folder, new)
            self.labels = new
        return label


def handler(store: Store, key: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def log_message(self, *_):
            pass

        def _send(self, body: bytes, kind: str, status: int = 200, **headers) -> None:
            self.send_response(status)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "X-Content-Type-Options": "nosniff",
                         "Cache-Control": "no-store", "Referrer-Policy": "no-referrer", **headers}.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _fail(self, status: HTTPStatus) -> None:
            self.close_connection = True
            self._send(status.phrase.encode(), "text/plain", status, Connection="close")

        def _allowed(self) -> bool:
            """The key is the first part of the path."""
            got = urlsplit(self.path).path.split("/")[1]
            return hmac.compare_digest(got.encode(), key.encode())

        def do_GET(self) -> None:
            if not self._allowed():
                return self._fail(HTTPStatus.FORBIDDEN)
            url = urlsplit(self.path)
            what = url.path.split("/", 2)[2] if url.path.count("/") > 1 else None
            if what is None:
                return self._send(b"", "text/plain", HTTPStatus.FOUND, Location=f"/{key}/")
            if what == "":
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if what == "api/tasks":
                return self._send(json.dumps(store.listing()).encode(), "application/json")
            task = store.tasks.get((parse_qs(url.query).get("id") or [""])[0])
            if what in ("crop", "photo") and task:
                path = store.folder / "crops" / task.crop if what == "crop" else ROOT / task.photo
                if path.is_file():
                    return self._send(path.read_bytes(), "image/png" if path.suffix.lower() == ".png" else "image/jpeg")
            return self._fail(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._allowed():
                return self._fail(HTTPStatus.FORBIDDEN)
            length = self.headers.get("Content-Length", "")
            if urlsplit(self.path).path != f"/{key}/api/save" or not length.isdigit() or int(length) > MAX_BODY:
                return self._fail(HTTPStatus.BAD_REQUEST)
            try:
                label = store.save(json.loads(self.rfile.read(int(length))))
            except (ValueError, AttributeError):
                return self._fail(HTTPStatus.BAD_REQUEST)
            self._send(json.dumps(asdict(label)).encode(), "application/json")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--second", help="another labels file in the same folder; plates where it differs come first")
    args = ap.parse_args()
    folder = ROOT / "data/processed/labelling" / args.name
    store = Store(folder, getpass.getuser(), args.second)
    if not store.tasks:
        ap.error(f"nothing to label in {folder}. Run scripts/prefill_labels.py first.")
    key = secrets.token_urlsafe(9)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(store, key))
    server.daemon_threads = True
    print(f"{len(store.tasks)} plates, {len(store.labels)} labelled. Open http://localhost:{args.port}/{key}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
