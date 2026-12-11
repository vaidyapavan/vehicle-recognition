"""Vehicle master and transactions."""
from __future__ import annotations

import datetime as dt
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from src.anpr.plate_format import normalise
from src.api import schemas as m
from src.api.common import Db, Operator, State, audit, changes, contains, midnight, now, paged
from src.api.errors import AppError, changed, not_found
from src.api.photos import compare_rows, image_or_404
from src.db.models import Image, Transaction, Vehicle

router = APIRouter(prefix="/api")
PageNo = Annotated[int, Query(ge=1, le=100_000)]
Search = Annotated[str, Query(max_length=60)]


def _locked(s: Session, model, key: int, what: str, version: int):
    row = s.get(model, key)
    if row is None:
        raise not_found(what)
    if row.version != version:
        raise changed()
    return row


# ---------------------------------------------------------------- vehicle master

@router.get("/vehicles", response_model=m.Page[m.VehicleRow])
def list_vehicles(s: Session = Db, who: str = Operator, q: Search = "", kind: m.Kind | None = None, page: PageNo = 1):
    query = select(Vehicle).order_by(Vehicle.number)
    if q := q.strip():
        query = query.where(or_(contains(Vehicle.number, normalise(q) or q), contains(Vehicle.owner, q), contains(Vehicle.transporter, q)))
    if kind:
        query = query.where(Vehicle.kind == kind)
    rows, info = paged(s, query, page)
    seen = {v: (n, at) for v, n, at in s.execute(
        select(Transaction.vehicle_id, func.count(), func.max(Transaction.created_at))
        .where(Transaction.vehicle_id.in_([r.id for r in rows])).group_by(Transaction.vehicle_id))}
    items = [m.VehicleRow(**m.VehicleOut.model_validate(r).model_dump(), visits=seen.get(r.id, (0, None))[0],
                          last_visit=seen.get(r.id, (0, None))[1]) for r in rows]
    return {"items": items, **info}


@router.post("/vehicles", response_model=m.VehicleOut, status_code=201)
def add_vehicle(body: m.VehicleIn, s: Session = Db, who: str = Operator):
    if s.scalar(select(Vehicle.id).where(Vehicle.number == body.number)):
        raise AppError(409, "DUPLICATE", f"{body.number} is already in the vehicle master.")
    row = Vehicle(**body.model_dump())
    s.add(row)
    s.flush()
    # Visits recorded before the vehicle was added now belong to it.
    for t in s.scalars(select(Transaction).where(Transaction.number == row.number, Transaction.vehicle_id.is_(None))):
        t.vehicle_id = row.id
    audit(s, who, "CREATE", "vehicle", row.id, number=row.number)
    s.commit()
    return row


@router.get("/vehicles/{key}", response_model=m.VehicleOut)
def get_vehicle(key: int, s: Session = Db, who: str = Operator):
    if (row := s.get(Vehicle, key)) is None:
        raise not_found("vehicle")
    return row


@router.put("/vehicles/{key}", response_model=m.VehicleOut)
def edit_vehicle(key: int, body: m.VehicleEdit, s: Session = Db, who: str = Operator):
    row = _locked(s, Vehicle, key, "vehicle", body.version)
    if s.scalar(select(Vehicle.id).where(Vehicle.number == body.number, Vehicle.id != key)):
        raise AppError(409, "DUPLICATE", f"{body.number} is already in the vehicle master.")
    if diff := changes(row, body.model_dump(exclude={"version"})):
        audit(s, who, "UPDATE", "vehicle", key, **diff)
    s.commit()
    s.refresh(row)
    return row


@router.delete("/vehicles/{key}", status_code=204)
def delete_vehicle(key: int, s: Session = Db, who: str = Operator):
    if (row := s.get(Vehicle, key)) is None:
        raise not_found("vehicle")
    if n := s.scalar(select(func.count()).select_from(Transaction).where(Transaction.vehicle_id == key)):
        raise AppError(409, "IN_USE", f"{row.number} has {n} transaction{'s' * (n != 1)}, so it cannot be deleted.")
    audit(s, who, "DELETE", "vehicle", key, number=row.number)
    s.delete(row)
    s.commit()


# ---------------------------------------------------------------- transactions

def _vehicle_id(s: Session, number: str) -> int | None:
    return s.scalar(select(Vehicle.id).where(Vehicle.number == number))


def _transaction(s: Session, key: int) -> Transaction:
    if (row := s.get(Transaction, key)) is None:
        raise not_found("transaction")
    return row


def _no_other_open(s: Session, number: str, key: int | None = None) -> None:
    other = s.scalar(select(Transaction.id).where(Transaction.number == number, Transaction.status == "OPEN", Transaction.id != (key or 0)))
    if other:
        raise AppError(409, "ALREADY_OPEN", f"{number} is already waiting for its second weight, in transaction {other}. "
                       "Finish or cancel that one first.", transaction_id=other)


def _take_photo(s: Session, row: Transaction, image_id: int | None, stage: str) -> Image | None:
    """Attach a photo to a transaction."""
    if image_id is None:
        return None
    image = image_or_404(s, image_id)
    if image.transaction_id not in (None, row.id) or (image.transaction_id == row.id and image.stage != stage):
        raise AppError(409, "PHOTO_USED", "That photo already belongs to a weighing. Use a new one.")
    image.transaction_id, image.stage = row.id, stage
    return image


def _photo(row: Transaction, stage: str) -> Image | None:
    return next((i for i in reversed(row.images) if i.stage == stage), None)


@router.get("/transactions", response_model=m.Page[m.TransactionOut])
def list_transactions(s: Session = Db, who: str = Operator, q: Search = "", status: m.Status | None = None,
                      day: dt.date | None = None, vehicle: int | None = None, page: PageNo = 1):
    query = select(Transaction).order_by(Transaction.id.desc())
    if q := q.strip():
        either = [contains(Transaction.number, normalise(q) or q), contains(Transaction.material, q)]
        if q.isdigit():
            either.append(Transaction.id == int(q[:9]))
        query = query.where(or_(*either))
    if status:
        query = query.where(Transaction.status == status)
    if vehicle:
        query = query.where(Transaction.vehicle_id == vehicle)
    if day:
        query = query.where(Transaction.created_at >= midnight(day), Transaction.created_at < midnight(day + dt.timedelta(1)))
    rows, info = paged(s, query, page)
    return {"items": rows, **info}


@router.post("/transactions", response_model=m.TransactionDetail, status_code=201)
def add_transaction(body: m.TransactionIn, s: Session = Db, who: str = Operator):
    """Start a visit. With `first`, the first weight and photo are saved at the same time."""
    _no_other_open(s, body.number)
    row = Transaction(number=body.number, vehicle_id=_vehicle_id(s, body.number), material=body.material, notes=body.notes, operator=who)
    s.add(row)
    s.flush()
    if body.first:
        _take_photo(s, row, body.first.image_id, "FIRST")
        row.first_weight, row.first_at = body.first.weight, now()
    audit(s, who, "CREATE", "transaction", row.id, number=row.number)
    s.commit()
    s.refresh(row)
    return row


@router.get("/transactions/{key}", response_model=m.TransactionDetail)
def get_transaction(key: int, s: Session = Db, who: str = Operator):
    row = s.scalar(select(Transaction).where(Transaction.id == key).options(selectinload(Transaction.images).joinedload(Image.recognition)))
    if row is None:
        raise not_found("transaction")
    return row


@router.put("/transactions/{key}", response_model=m.TransactionDetail)
def edit_transaction(key: int, body: m.TransactionEdit, s: Session = Db, who: str = Operator):
    row = _locked(s, Transaction, key, "transaction", body.version)
    if body.second_weight is not None and body.first_weight is None:
        raise AppError(422, "NO_FIRST_WEIGHT", "Enter the first weight before the second.")
    status = "CANCELLED" if body.cancelled else "OPEN" if body.second_weight is None else "COMPLETED"
    if status == "OPEN":
        _no_other_open(s, body.number, key)
    new = body.model_dump(exclude={"version", "cancelled"}) | {"status": status, "vehicle_id": _vehicle_id(s, body.number)}
    for which in ("first", "second"):
        if getattr(row, f"{which}_at") is None and new[f"{which}_weight"] is not None:
            new[f"{which}_at"] = now()
        elif new[f"{which}_weight"] is None:
            new[f"{which}_at"] = None
    if diff := changes(row, new):
        audit(s, who, "UPDATE", "transaction", key, **diff)
    s.commit()
    s.refresh(row)
    return row


@router.delete("/transactions/{key}", status_code=204)
def delete_transaction(key: int, s: Session = Db, who: str = Operator):
    row = _transaction(s, key)
    if row.status != "CANCELLED":
        raise AppError(409, "NOT_CANCELLED", "Cancel the transaction before deleting it.")
    audit(s, who, "DELETE", "transaction", key, number=row.number, first=str(row.first_weight), second=str(row.second_weight))
    s.delete(row)
    s.commit()


@router.post("/transactions/{key}/first-weight", response_model=m.TransactionDetail)
def first_weight(key: int, body: m.FirstIn, s: Session = Db, who: str = Operator):
    row = _transaction(s, key)
    if row.status != "OPEN" or row.first_weight is not None:
        raise AppError(409, "ALREADY_WEIGHED", "This transaction already has a first weight.")
    _take_photo(s, row, body.image_id, "FIRST")
    row.first_weight, row.first_at = body.weight, now()
    audit(s, who, "UPDATE", "transaction", key, first_weight=[None, str(body.weight)])
    s.commit()
    s.refresh(row)
    return row


@router.post("/transactions/{key}/compare", response_model=m.MatchDetail)
def compare_transaction(key: int, body: m.CompareSecond, s: Session = Db, who: str = Operator, app=State):
    """Compare a new photo with the one taken at the first weight."""
    row = _transaction(s, key)
    first = _photo(row, "FIRST")
    if first is None:
        raise AppError(409, "NO_FIRST_PHOTO", "This transaction has no first-weight photo to compare with.")
    match = compare_rows(s, app, first, image_or_404(s, body.image_id), row.id)
    s.commit()
    return match


@router.post("/transactions/{key}/second-weight", response_model=m.TransactionDetail)
def second_weight(key: int, body: m.SecondIn, s: Session = Db, who: str = Operator, app=State):
    """Finish a visit. Unless the photos clearly match, the operator has to decide."""
    row = _transaction(s, key)
    if row.status != "OPEN":
        raise AppError(409, "NOT_OPEN", "This transaction is already finished or cancelled.")
    if row.first_weight is None:
        raise AppError(409, "NO_FIRST_WEIGHT", "Save the first weight before the second.")
    first, note = _photo(row, "FIRST"), {}
    if first is not None:
        if body.image_id is None:
            raise AppError(422, "NO_PHOTO", "Add a photo of the vehicle before saving the second weight.")
        image = image_or_404(s, body.image_id)
        if image.transaction_id not in (None, row.id) or image.id == first.id:
            raise AppError(409, "PHOTO_USED", "That photo already belongs to a weighing. Use a new one.")
        match = compare_rows(s, app, first, image, row.id)
        if body.same is not None:
            match.truth_same, match.truth_by, match.truth_at = body.same, who, now()
        if body.same is False:
            audit(s, who, "UPDATE", "match", match.id, truth_same=[None, "False"])
            s.commit()
            raise AppError(409, "DIFFERENT_VEHICLE", "You marked these as different vehicles, so the second weight was not saved.", match_id=match.id)
        # A match with a warning was made on looks alone, or the plate may have been swapped.
        if (match.decision != "SAME" or match.warning) and body.same is None:
            s.commit()
            raise AppError(409, "NEEDS_CHECK", "Check that both photos show the same vehicle before saving.", match_id=match.id)
        note = {"match": match.decision, "operator_says_same": body.same}
        _take_photo(s, row, body.image_id, "SECOND")
    elif body.image_id is not None:
        _take_photo(s, row, body.image_id, "SECOND")
    row.second_weight, row.second_at, row.status = body.weight, now(), "COMPLETED"
    audit(s, who, "UPDATE", "transaction", key, second_weight=[None, str(body.weight)], **note)
    s.commit()
    s.refresh(row)
    return row
