"""Small helpers shared by the routes."""
from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from zoneinfo import ZoneInfo

from fastapi import Depends, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.auth import operator
from src.db.models import Audit
from src.db.session import session

IST = ZoneInfo("Asia/Kolkata")
PAGE = 25


def db() -> Iterator[Session]:
    with session() as s:
        yield s


Operator = Depends(operator)
Db = Depends(db)


def now() -> dt.datetime:
    return dt.datetime.now(IST)


def midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(), IST)


def audit(s: Session, who: str, action: str, entity: str, entity_id: int, **detail) -> None:
    s.add(Audit(operator=who, action=action, entity=entity, entity_id=entity_id, detail=detail))


def paged(s: Session, query, page: int, size: int = PAGE) -> tuple[list, dict]:
    total = s.scalar(select(func.count()).select_from(query.order_by(None).subquery())) or 0
    rows = list(s.scalars(query.limit(size).offset((page - 1) * size)).unique())
    return rows, {"total": total, "page": page, "pages": max(1, -(-total // size))}


def contains(column, text: str):
    """Case-insensitive search that treats % and _ as ordinary characters."""
    return column.icontains(text, autoescape=True)


def changes(row, new: dict) -> dict:
    """Set the given fields, and return what changed, for the audit log."""
    out = {}
    for k, v in new.items():
        old = getattr(row, k)
        if old != v:
            out[k] = [None if x is None else str(x) for x in (old, v)]
            setattr(row, k, v)
    return out


def state(request: Request):
    return request.app.state


State = Depends(state)
