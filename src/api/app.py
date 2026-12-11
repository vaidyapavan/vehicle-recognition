"""The application.

    python -m src.api.app
"""
from __future__ import annotations

import html
import logging
import queue
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import insert, text
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from src.api import routes_photos, routes_progress, routes_records
from src.api import schemas as m
from src.api.ai import Recogniser
from src.api.auth import HOURS, Auth
from src.api.cameras import Cameras
from src.api.common import Db, now
from src.api.errors import AppError, changed
from src.api.store import PhotoStore
from src.config import Settings, settings
from src.db.models import Heartbeat, RequestLog, User
from src.db.session import session

log = logging.getLogger("vrs")
STATIC = Path(__file__).resolve().parents[1] / "ui/static"
CSP = "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"


class Recorder:
    """Writes the request log in the background, so that it does not slow the operator down."""

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue(10_000)
        self.counts: Counter = Counter()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def add(self, **row) -> None:
        self.counts[row["status"]] += 1
        try:
            self._q.put_nowait({"at": now(), **row})
        except queue.Full:
            pass

    def start(self, ai: Recogniser) -> None:
        self._thread = threading.Thread(target=self._run, args=(ai,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def _run(self, ai: Recogniser) -> None:
        minute = None
        while not self._stop.wait(1):
            try:
                self._flush()
                at = now().replace(second=0, microsecond=0)
                if at != minute and ai.state == "ready":
                    with session() as s:
                        s.execute(upsert(Heartbeat).values(minute=at, gpu_mb=ai.gpu_mb()).on_conflict_do_nothing())
                        s.commit()
                    minute = at
            except Exception:
                log.exception("the request log could not be written")
        self._flush()

    def _flush(self) -> None:
        rows = []
        while not self._q.empty():
            rows.append(self._q.get_nowait())
        if rows:
            with session() as s:
                s.execute(insert(RequestLog), rows)
                s.commit()


def create_app(cfg: Settings | None = None, ai: Recogniser | None = None) -> FastAPI:
    cfg, ai = cfg or settings(), ai or Recogniser()
    recorder = Recorder()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        ai.start()
        recorder.start(ai)
        yield
        app.state.cameras.close()
        recorder.stop()
        ai.stop()

    app = FastAPI(title="Vehicle recognition", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.settings, app.state.ai, app.state.recorder = cfg, ai, recorder
    app.state.store, app.state.cameras = PhotoStore(cfg.images), Cameras(cfg.cameras)
    app.state.auth = Auth(cfg.database_url, cfg.database)
    started = time.time()

    # ---- errors: always a code and a sentence

    def fail(request: Request, status: int, code: str, message: str, **extra) -> JSONResponse:
        request.state.code = code
        return JSONResponse({"code": code, "message": message, **extra}, status)

    @app.exception_handler(AppError)
    def _app_error(request: Request, e: AppError):
        return fail(request, e.status, e.code, e.message, **e.extra)

    @app.exception_handler(RequestValidationError)
    def _invalid(request: Request, e: RequestValidationError):
        fields = {}
        for err in e.errors():
            fields.setdefault(str(err["loc"][-1]), err["msg"].removeprefix("Value error, "))
        return fail(request, 422, "INVALID", "Check what you entered: " + "; ".join(f"{k}: {v}" for k, v in fields.items()), fields=fields)

    @app.exception_handler(StaleDataError)
    def _stale(request: Request, _: StaleDataError):
        e = changed()
        return fail(request, e.status, e.code, e.message)

    @app.exception_handler(IntegrityError)
    def _integrity(request: Request, _: IntegrityError):
        return fail(request, 409, "CONFLICT", "That clashes with another record. Reload and try again.")

    @app.exception_handler(OperationalError)
    def _db_down(request: Request, _: OperationalError):
        return fail(request, 503, "DATABASE_DOWN", "The database is not answering. Tell the person who runs this system.")

    # ---- every request

    @app.middleware("http")
    async def _watch(request: Request, call_next):
        start = time.perf_counter()
        request.state.code = ""
        length, limit = request.headers.get("content-length"), (cfg.max_image_mb + 1) * 2**20
        if request.method in ("POST", "PUT") and (not (length or "").isdigit() or int(length) > limit):
            code, status = ("TOO_LARGE", 413) if length else ("NO_LENGTH", 411)
            response: Response = fail(request, status, code, f"The photo is larger than {cfg.max_image_mb} MB.")
        else:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("%s %s failed", request.method, request.url.path)
                response = fail(request, 500, "UNEXPECTED", "Something went wrong. Try again, and tell the person who runs this system if it repeats.")
        path = request.url.path
        if path.startswith("/api/") and "x-vrs-self-test" not in request.headers and not path.endswith(("/file", "/frame", "/summary")):
            route = getattr(request.scope.get("route"), "path", "unknown")
            recorder.add(method=request.method, route=route[:80], status=response.status_code, code=request.state.code[:40],
                         ms=round((time.perf_counter() - start) * 1000, 1))
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = CSP
        response.headers["Referrer-Policy"] = "same-origin"
        if not path.startswith("/api/images/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    # ---- sign-in and health

    def let_in(user: User, request: Request, response: Response) -> dict:
        auth = app.state.auth
        response.set_cookie(auth.name, auth.cookie(user.name), max_age=HOURS * 3600, httponly=True, samesite="lax", secure=request.url.scheme == "https")
        return {"operator": user.name}

    @app.post("/api/sign-in")
    def sign_in(body: m.SignIn, request: Request, response: Response, s: Session = Db):
        return let_in(app.state.auth.sign_in(s, body.username, body.password), request, response)

    @app.post("/api/sign-up", status_code=201)
    def sign_up(body: m.SignUp, request: Request, response: Response, s: Session = Db):
        if not cfg.allow_sign_up:
            raise AppError(403, "SIGN_UP_OFF", "New accounts are switched off. Ask the person who runs this system.")
        return let_in(app.state.auth.sign_up(s, body.username, body.name, body.password), request, response)

    @app.post("/api/sign-out", status_code=204)
    def sign_out(response: Response):
        response.delete_cookie(app.state.auth.name)

    @app.get("/health")
    def health():
        try:
            with session() as s:
                s.execute(text("SELECT 1"))
            database = "ok"
        except Exception:
            database = "down"
        ok = database == "ok" and ai.state == "ready"
        return JSONResponse({"status": "ok" if ok else "not ready", "database": database, "models": ai.state, "model": ai.model,
                             "up_seconds": round(time.time() - started)}, 200 if ok else 503)

    @app.get("/metrics")
    def metrics():
        lines = ["# TYPE vrs_requests_total counter"]
        lines += [f'vrs_requests_total{{status="{k}"}} {v}' for k, v in sorted(recorder.counts.items())]
        lines += ["# TYPE vrs_models_ready gauge", f"vrs_models_ready {int(ai.state == 'ready')}", "# TYPE vrs_gpu_mb gauge", f"vrs_gpu_mb {ai.gpu_mb()}",
                  "# TYPE vrs_up_seconds gauge", f"vrs_up_seconds {time.time() - started:.0f}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    app.include_router(routes_records.router)
    app.include_router(routes_photos.router)
    app.include_router(routes_progress.router)

    @app.get("/")
    def home():
        return HTMLResponse((STATIC / "index.html").read_text().replace("{client}", html.escape(cfg.client)))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2"):        # the CRUD test's own requests
        logging.getLogger(name).setLevel(logging.WARNING)
    cfg = settings()
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning", timeout_graceful_shutdown=10)


if __name__ == "__main__":
    main()
