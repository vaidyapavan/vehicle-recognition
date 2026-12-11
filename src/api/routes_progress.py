"""The 7-day test: progress, results, the CRUD test and reports."""
from __future__ import annotations

import datetime as dt
import threading

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api import crud_check
from src.api import schemas as m
from src.api.common import Db, Operator, State, midnight, now
from src.api.errors import AppError
from src.db.models import CrudRun, Image, ImageTruth, Match, Recognition, Setting, Transaction
from src.reports import stats

router = APIRouter(prefix="/api")
_building = threading.Lock()


def _day_number(start: dt.date | None, today: dt.date) -> int | None:
    """1 to 7 during the test. 0 before it starts, 8 after it ends."""
    return None if start is None else min(max((today - start).days + 1, 0), stats.DAYS + 1)


@router.get("/summary")
def summary(s: Session = Db, who: str = Operator, app=State):
    """What every screen shows: who is signed in, the day of the test, and what is waiting."""
    start = stats.test_start(s)
    count = lambda q: s.scalar(q) or 0
    return {
        "operator": who, "demo": app.settings.demo, "state": app.ai.state, "cameras": app.cameras.names(), "computer_camera": app.settings.computer_camera,
        "start": start, "day": _day_number(start, now().date()), "days": stats.DAYS,
        "open": count(select(func.count()).select_from(Transaction).where(Transaction.status == "OPEN")),
        "unchecked_photos": count(select(func.count()).select_from(Image).join(Recognition).outerjoin(ImageTruth).where(ImageTruth.id.is_(None))),
        "unchecked_matches": count(select(func.count()).select_from(Match).where(Match.truth_same.is_(None))),
    }


@router.get("/test")
def test_results(s: Session = Db, who: str = Operator):
    """Results for each day of the test, and for all of it."""
    start, today = stats.test_start(s), now().date()
    if start is None:
        return {"start": None, "day": None, "days": [], "total": None}
    days = []
    for i in range(stats.DAYS):
        day = start + dt.timedelta(i)
        if day > today:
            days.append({"date": day, "stats": None})
            continue
        days.append({"date": day, "stats": stats.collect(s, midnight(day), midnight(day + dt.timedelta(1)))})
    total = stats.collect(s, midnight(start), midnight(start + dt.timedelta(stats.DAYS)))
    return {"start": start, "day": _day_number(start, today), "days": days, "total": total}


@router.put("/test/dates")
def set_dates(body: m.TestDates, s: Session = Db, who: str = Operator):
    """Set the first day of the test."""
    row = s.get(Setting, "test_start") or Setting(key="test_start")
    row.value = body.start.isoformat()
    s.add(row)
    s.commit()
    return {"start": body.start}


# ---------------------------------------------------------------- CRUD test

@router.get("/crud-test")
def crud_runs(s: Session = Db, who: str = Operator):
    runs = list(s.scalars(select(CrudRun).order_by(CrudRun.id.desc()).limit(20)))
    return [{"id": r.id, "at": r.at, "operator": r.operator, "passed": r.passed, "failed": r.failed, "checks": r.checks} for r in runs]


@router.post("/crud-test", status_code=201)
async def run_crud_test(request: Request, s: Session = Db, who: str = Operator):
    from starlette.testclient import TestClient

    def go() -> list[dict]:
        client = TestClient(request.app, cookies={request.app.state.auth.name: request.app.state.auth.cookie(stats.CRUD_OPERATOR)}, headers={"x-vrs-self-test": "1"},
                            raise_server_exceptions=False)
        return crud_check.run(client)

    try:
        checks = await run_in_threadpool(go)
    except RuntimeError as e:
        raise AppError(409, "RUNNING", "The CRUD test is already running.") from e
    bad = sum(not c["passed"] for c in checks)
    row = CrudRun(operator=who, passed=len(checks) - bad, failed=bad, checks=checks)
    s.add(row)
    s.commit()
    return {"id": row.id, "at": row.at, "operator": who, "passed": row.passed, "failed": row.failed, "checks": checks}


# ---------------------------------------------------------------- reports

@router.get("/reports")
def list_reports(who: str = Operator, app=State):
    folder = app.settings.reports
    files = sorted((p for p in folder.glob("*") if p.suffix in (".pdf", ".docx")), key=lambda p: -p.stat().st_mtime) if folder.exists() else []
    return [{"name": p.name, "kb": round(p.stat().st_size / 1024), "at": dt.datetime.fromtimestamp(p.stat().st_mtime, now().tzinfo)} for p in files]


@router.post("/reports", status_code=201)
def make_report(body: m.ReportIn, s: Session = Db, who: str = Operator, app=State):
    from src.reports import build

    start = stats.test_start(s)
    if start is None:
        raise AppError(409, "NO_TEST", "Set the first day of the test first.")
    if body.kind == "daily" and body.day is None:
        raise AppError(422, "NO_DAY", "Choose a day.")
    with _building:
        try:
            files = build.make(s, app.store, app.settings, body.kind, body.day)
        except build.ReportError as e:
            raise AppError(500, "REPORT_FAILED", str(e)) from e
    return {"files": [f.name for f in files]}


@router.get("/reports/{name}")
def get_report(name: str, who: str = Operator, app=State):
    path = app.settings.reports / name
    if path.parent != app.settings.reports or path.suffix not in (".pdf", ".docx") or not path.is_file():
        raise AppError(404, "NOT_FOUND", "That report does not exist.")
    return FileResponse(path, filename=name)
