"""Test results from the database, for any period. The dashboard and every report use these same numbers."""
from __future__ import annotations

import datetime as dt
import math
from collections import Counter, defaultdict

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from src.anpr.evaluate import edit_distance
from src.db.models import CONDITIONS, Audit, CrudRun, Heartbeat, Image, Match, RequestLog, Setting, Transaction
from src.db.models import Recognition as Rec
from src.matching.decide import DIFFERENT, SAME

DAYS = 7
CRUD_OPERATOR = "CRUD test"     # changes made by the self-test are counted apart from real ones


def rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def interval(part: int, whole: int) -> tuple[float, float] | None:
    """Wilson 95% interval: the range the true rate probably lies in, given how few were checked."""
    if not whole:
        return None
    z, p = 1.96, part / whole
    mid = (p + z * z / (2 * whole)) / (1 + z * z / whole)
    half = z * math.sqrt(p * (1 - p) / whole + z * z / (4 * whole * whole)) / (1 + z * z / whole)
    return max(0.0, mid - half), min(1.0, mid + half)


def score(part: int, whole: int) -> dict:
    return {"right": part, "of": whole, "rate": rate(part, whole), "range": interval(part, whole)}


def spread(ms: list[float]) -> dict:
    """Typical and slow times. 95% of them are at or under `p95`."""
    if not ms:
        return {"n": 0, "p50": None, "p95": None}
    ms = sorted(ms)
    at = lambda q: round(ms[min(len(ms) - 1, math.ceil(q * len(ms)) - 1)])
    return {"n": len(ms), "p50": at(0.5), "p95": at(0.95)}


def test_start(s: Session) -> dt.date | None:
    row = s.get(Setting, "test_start")
    return dt.date.fromisoformat(row.value) if row and row.value else None


def collect(s: Session, start: dt.datetime, end: dt.datetime) -> dict:
    """Everything measured from `start` up to `end`."""
    return {"number": _numbers(s, start, end), "vehicle": _vehicles(s, start, end), "compare": _matches(s, start, end),
            "work": _work(s, start, end), "speed": _speed(s, start, end), "uptime": _uptime(s, start, end), "crud": _crud(s, start, end)}


def _checked_images(s: Session, start, end) -> list[Image]:
    return list(s.scalars(select(Image).join(Image.recognition).join(Image.truth).where(Image.created_at >= start, Image.created_at < end)
                          .options(joinedload(Image.recognition), joinedload(Image.truth)).order_by(Image.id)))


def _tags(image: Image) -> list[tuple[str, str]]:
    c = image.conditions or {}
    return [(k, c[k]) for k in CONDITIONS if c.get(k)]


def _by_condition(counts: dict[tuple[str, str], list[int]]) -> list[dict]:
    """In the order the conditions are listed. "day and night" comes after "day"."""
    order = [(g, n) for g, names in CONDITIONS.items() for n in names]
    rank = lambda key: [order.index((key[0], n)) for n in key[1].split(" and ")]
    return [{"group": k[0], "name": k[1], **score(*counts[k])} for k in sorted(counts, key=rank)]


def _pair_tags(a: Image, b: Image) -> list[tuple[str, str]]:
    """("light", "day") if both photos were taken by day, ("light", "day and night") if one was taken at night."""
    x, y = a.conditions or {}, b.conditions or {}
    return [(g, " and ".join(sorted({x[g], y[g]}, key=names.index))) for g, names in CONDITIONS.items() if x.get(g) and y.get(g)]


def _numbers(s: Session, start, end) -> dict:
    """Number recognition, against the actual numbers."""
    rows = _checked_images(s, start, end)
    readable = [i for i in rows if i.truth.readable]
    unreadable = [i for i in rows if not i.truth.readable]
    right, edits, letters = 0, 0, 0
    tags: dict = defaultdict(lambda: [0, 0])
    errors = []
    trusted = [i for i in readable if i.recognition.trusted]
    for i in readable:
        ok = i.recognition.number == i.truth.number
        right += ok
        edits += min(edit_distance(i.truth.number, i.recognition.number), len(i.truth.number))
        letters += len(i.truth.number)
        for t in _tags(i):
            tags[t][0] += ok
            tags[t][1] += 1
        if not ok:
            errors.append({"image_id": i.id, "actual": i.truth.number, "read": i.recognition.number, "trusted": i.recognition.trusted,
                           "tags": [v for _, v in _tags(i)]})
    n_photos = s.scalar(select(func.count()).select_from(Image).join(Image.recognition).where(Image.created_at >= start, Image.created_at < end))
    valid = s.scalar(select(func.count()).select_from(Image).join(Image.recognition)
                     .where(Image.created_at >= start, Image.created_at < end, Rec.valid))
    return {"photos": n_photos, "valid": valid, "checked": len(rows), "exact": score(right, len(readable)),
            "characters": 1 - edits / letters if letters else None, "unreadable": len(unreadable),
            "trusted": score(sum(i.recognition.number == i.truth.number for i in trusted), len(trusted)),
            "by": _by_condition(tags), "errors": errors}


def _vehicles(s: Session, start, end) -> dict:
    """Image recognition: whether the vehicle was found, and its type."""
    rows = [i for i in _checked_images(s, start, end) if i.truth.kind]
    real = [i for i in rows if i.truth.kind != "none"]
    found = sum(bool(i.recognition.vehicle_kind) for i in real)
    known = [i for i in real if i.truth.kind in ("truck", "bus", "car", "motorcycle")]   # the types the system can tell apart
    right = sum(i.recognition.vehicle_kind == i.truth.kind for i in known)
    kinds: dict = defaultdict(lambda: [0, 0])
    tags: dict = defaultdict(lambda: [0, 0])
    errors = []
    for i in real:
        ok = bool(i.recognition.vehicle_kind) and (i not in known or i.recognition.vehicle_kind == i.truth.kind)
        kinds[i.truth.kind][0] += ok
        kinds[i.truth.kind][1] += 1
        for t in _tags(i):
            tags[t][0] += ok
            tags[t][1] += 1
        if not ok:
            errors.append({"image_id": i.id, "actual": i.truth.kind, "read": i.recognition.vehicle_kind or "nothing found"})
    empty = [i for i in rows if i.truth.kind == "none"]
    return {"checked": len(rows), "found": score(found, len(real)), "kind": score(right, len(known)),
            "false_alarms": score(sum(bool(i.recognition.vehicle_kind) for i in empty), len(empty)),
            "by_kind": [{"name": k, **score(*v)} for k, v in sorted(kinds.items(), key=lambda kv: -kv[1][1])], "by": _by_condition(tags),
            "errors": errors}


def _matches(s: Session, start, end) -> dict:
    """Image comparison, against what a person says."""
    rows = list(s.scalars(select(Match).where(Match.created_at >= start, Match.created_at < end).order_by(Match.id)
                          .options(joinedload(Match.first_image), joinedload(Match.second_image))))
    checked = [r for r in rows if r.truth_same is not None]
    grid = Counter((r.truth_same, r.decision) for r in checked)
    n_same, n_diff = (sum(v for (t, _), v in grid.items() if t is k) for k in (True, False))
    tp, fn, fp, tn = grid[True, SAME], grid[True, DIFFERENT], grid[False, SAME], grid[False, DIFFERENT]
    tags: dict = defaultdict(lambda: [0, 0])
    errors = []
    for r in checked:
        ok = (r.decision == SAME) == r.truth_same and r.decision in (SAME, DIFFERENT)
        for t in _pair_tags(r.first_image, r.second_image):
            tags[t][0] += ok
            tags[t][1] += 1
        if r.decision in (SAME, DIFFERENT) and not ok:
            errors.append({"match_id": r.id, "images": [r.first_image_id, r.second_image_id], "actual": SAME if r.truth_same else DIFFERENT,
                           "read": r.decision, "reason": r.reason})
    decisions = Counter(r.decision for r in rows)
    return {"total": len(rows), "same": decisions[SAME], "different": decisions[DIFFERENT], "review": decisions["REVIEW"],
            "alerts": sum(r.fraud_alert for r in rows), "checked": len(checked), "really_same": n_same, "really_different": n_diff,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn, "review_same": grid[True, "REVIEW"], "review_different": grid[False, "REVIEW"],
            "accuracy": score(tp + tn, tp + tn + fp + fn), "overall": score(tp + tn, len(checked)),
            "far": score(fp, n_diff), "frr": score(fn, n_same), "by": _by_condition(tags), "errors": errors}


def _work(s: Session, start, end) -> dict:
    def count(column, *where) -> int:
        return s.scalar(select(func.count()).select_from(column.class_).where(column >= start, column < end, *where)) or 0

    return {"opened": count(Transaction.created_at), "completed": count(Transaction.second_at, Transaction.status == "COMPLETED"),
            "vehicles": s.scalar(select(func.count(Transaction.number.distinct())).where(Transaction.created_at >= start, Transaction.created_at < end)) or 0,
            "photos": count(Image.created_at)}


def _speed(s: Session, start, end) -> dict:
    look = list(s.scalars(select(Rec.ms).join(Rec.image).where(Image.created_at >= start, Image.created_at < end)))
    pair = list(s.scalars(select(Match.ms).where(Match.created_at >= start, Match.created_at < end)))
    reqs = s.execute(select(RequestLog.ms, RequestLog.status).where(RequestLog.at >= start, RequestLog.at < end)).all()
    codes = s.execute(select(RequestLog.code, func.count()).where(RequestLog.at >= start, RequestLog.at < end, RequestLog.status >= 500)
                      .group_by(RequestLog.code).order_by(func.count().desc())).all()
    failed = sum(st >= 500 for _, st in reqs)
    return {"look": spread(look), "pair": spread(pair), "pages": spread([ms for ms, _ in reqs]), "requests": len(reqs), "failed": failed,
            "failed_rate": rate(failed, len(reqs)), "codes": [{"code": c or "UNKNOWN", "n": n} for c, n in codes]}


def _uptime(s: Session, start, end) -> dict:
    """Share of each day's working hours, from the first minute seen to the last, that the system was ready."""
    beats = s.execute(select(Heartbeat.minute, Heartbeat.gpu_mb).where(Heartbeat.minute >= start, Heartbeat.minute < end).order_by(Heartbeat.minute)).all()
    days: dict[dt.date, list[dt.datetime]] = defaultdict(list)
    for minute, _ in beats:
        days[minute.astimezone(start.tzinfo).date()].append(minute)
    span = sum(round((v[-1] - v[0]).total_seconds() / 60) + 1 for v in days.values())
    return {"minutes": len(beats), "span": span, "rate": rate(len(beats), span), "gpu_mb": max((g for _, g in beats), default=0)}


def _crud(s: Session, start, end) -> dict:
    """Counts of records created, changed and deleted, and the self-test's results."""
    rows = s.execute(select(Audit.entity, Audit.action, func.count()).where(Audit.at >= start, Audit.at < end, Audit.operator != CRUD_OPERATOR)
                     .group_by(Audit.entity, Audit.action))
    table: dict[str, dict[str, int]] = {}
    for entity, action, n in rows:
        table.setdefault(entity, {"CREATE": 0, "UPDATE": 0, "DELETE": 0})[action] = n
    runs = list(s.scalars(select(CrudRun).where(CrudRun.at >= start, CrudRun.at < end).order_by(CrudRun.id)))
    return {"records": table, "runs": [{"id": r.id, "at": r.at.isoformat(), "passed": r.passed, "failed": r.failed, "operator": r.operator} for r in runs],
            "latest": runs[-1].checks if runs else []}
