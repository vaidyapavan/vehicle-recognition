"""Photos, number recognition, image comparison, cameras, and what a person says a photo really shows."""
from __future__ import annotations

import datetime as dt
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, joinedload

from src.anpr.plate_format import normalise
from src.api import schemas as m
from src.api.cameras import jpeg
from src.api.common import Db, Operator, State, audit, contains, midnight, now, paged
from src.api.errors import AppError, not_found
from src.api.photos import compare_rows, image_or_404, recognise, recognised, save_photo
from src.db.models import Image, ImageTruth, Match, Recognition, Transaction, Vehicle

router = APIRouter(prefix="/api")
PageNo = Annotated[int, Query(ge=1, le=100_000)]
CACHE = {"Cache-Control": "private, max-age=31536000, immutable"}       # a photo never changes


def _detail(s: Session, image: Image) -> m.ImageDetail:
    out = m.ImageDetail.model_validate(image)
    if image.recognition and image.recognition.number:
        n = image.recognition.number
        if v := s.scalar(select(Vehicle).where(Vehicle.number == n)):
            out.vehicle = m.VehicleOut.model_validate(v)
        out.open_transaction = s.scalar(select(Transaction.id).where(Transaction.number == n, Transaction.status == "OPEN").limit(1))
    return out


def _add(s: Session, app, data: bytes, who: str, stage: str, source: str, conditions: dict, look: bool) -> m.ImageDetail:
    image, picture = save_photo(s, app, data, who, stage, source, conditions)
    if look:
        try:
            recognise(s, app, image, picture)
        except AppError as e:
            e.extra["image_id"] = image.id      # the photo is kept, and can be tried again
            raise
    return _detail(s, image)


@router.post("/anpr/recognize", response_model=m.ImageDetail, status_code=201)
def recognize(file: Annotated[UploadFile, File()], s: Session = Db, who: str = Operator, app=State,
              stage: Annotated[m.Stage, Form()] = "TEST", source: Annotated[str, Form(max_length=20, pattern="^(upload|webcam)$")] = "upload",
              light: Annotated[m.Light, Form()] = "", angle: Annotated[m.Angle, Form()] = "", movement: Annotated[m.Movement, Form()] = ""):
    """Store a photo, read its number and find the vehicle in it."""
    data = file.file.read(app.settings.max_image_mb * 1024 * 1024 + 1)
    return _add(s, app, data, who, stage, source, {"light": light, "angle": angle, "movement": movement}, True)


@router.post("/images", response_model=m.ImageDetail, status_code=201)
def upload(file: Annotated[UploadFile, File()], s: Session = Db, who: str = Operator, app=State,
           stage: Annotated[m.Stage, Form()] = "TEST"):
    """Store a photo without looking at it."""
    data = file.file.read(app.settings.max_image_mb * 1024 * 1024 + 1)
    return _add(s, app, data, who, stage, "upload", {}, False)


@router.get("/images", response_model=m.Page[m.ImageOut])
def list_images(s: Session = Db, who: str = Operator, q: Annotated[str, Query(max_length=40)] = "", stage: m.Stage | None = None,
                day: dt.date | None = None, checked: bool | None = None, page: PageNo = 1):
    query = (select(Image).outerjoin(Image.recognition).outerjoin(Image.truth).order_by(Image.id.desc())
             .options(joinedload(Image.recognition), joinedload(Image.truth)))
    if q := normalise(q):
        query = query.where(or_(contains(Recognition.number, q), contains(ImageTruth.number, q)))
    if stage:
        query = query.where(Image.stage == stage)
    if day:
        query = query.where(Image.created_at >= midnight(day), Image.created_at < midnight(day + dt.timedelta(1)))
    if checked is not None:
        query = query.where(Recognition.id.is_not(None), ImageTruth.id.is_not(None) if checked else ImageTruth.id.is_(None))
    rows, info = paged(s, query, page, 24)
    return {"items": rows, **info}


@router.get("/images/{key}", response_model=m.ImageDetail)
def get_image(key: int, s: Session = Db, who: str = Operator):
    return _detail(s, image_or_404(s, key))


@router.get("/images/{key}/file")
def image_file(key: int, s: Session = Db, who: str = Operator, app=State, thumb: bool = False):
    image = image_or_404(s, key)
    if thumb and (small := app.store.thumb(image.path)).is_file():
        return FileResponse(small, media_type="image/jpeg", headers=CACHE)
    return FileResponse(app.store.file(image.path), media_type=image.media_type, headers=CACHE)


@router.get("/images/{key}/verify")
def verify_image(key: int, s: Session = Db, who: str = Operator, app=State):
    """Whether the file on disk is still exactly the photo that was stored."""
    image = image_or_404(s, key)
    return {"ok": app.store.checksum(image.path) == image.sha256}


@router.put("/images/{key}/conditions", response_model=m.ImageOut)
def set_conditions(key: int, body: m.ConditionsIn, s: Session = Db, who: str = Operator):
    image = image_or_404(s, key)
    new = {k: v for k, v in body.model_dump().items() if v}
    if new != image.conditions:
        audit(s, who, "UPDATE", "photo", key, conditions=[image.conditions, new])
        image.conditions = new
    s.commit()
    return image


@router.post("/images/{key}/recognize", response_model=m.ImageDetail)
def recognize_again(key: int, s: Session = Db, who: str = Operator, app=State):
    image = image_or_404(s, key)
    recognise(s, app, image)
    return _detail(s, image)


@router.delete("/images/{key}", status_code=204)
def delete_image(key: int, s: Session = Db, who: str = Operator, app=State):
    image = image_or_404(s, key)
    if image.transaction_id:
        raise AppError(409, "IN_USE", f"This photo belongs to transaction {image.transaction_id}, so it cannot be deleted.")
    path = image.path
    audit(s, who, "DELETE", "photo", key)
    s.delete(image)
    s.commit()
    app.store.delete(path)


@router.get("/images/{key}/candidates", response_model=list[m.Candidate])
def candidates(key: int, s: Session = Db, who: str = Operator, app=State):
    """Open transactions this photo may be the second weight of, likeliest first."""
    image = image_or_404(s, key)
    seen, out = recognised(s, app, image), []
    waiting = s.scalars(select(Transaction).where(Transaction.status == "OPEN", Transaction.first_weight.is_not(None))
                        .order_by(Transaction.id.desc()).limit(200).options(joinedload(Transaction.images).joinedload(Image.recognition))).unique()
    for t in waiting:
        first = next((i for i in reversed(t.images) if i.stage == "FIRST"), None)
        if first is None or first.recognition is None or first.id == key:
            same = bool(seen.number) and seen.number == t.number
            out.append(((0 if same else 1, 0), m.Candidate(transaction=m.TransactionOut.model_validate(t), first_image_id=None, decision="REVIEW",
                       reason="This transaction has no first-weight photo.", visual_similarity=None, plate_similarity=1.0 if same else None)))
            continue
        d = app.ai.judge(first.recognition, seen)
        # The number the operator typed at the first weight counts too, in case the system misread it.
        typed = bool(seen.number) and seen.number == t.number
        rank = 0 if d.decision == "SAME" or typed else 1 if d.decision == "REVIEW" else 2
        out.append(((rank, -(d.visual_similarity or 0) - (d.plate_similarity or 0)),
                    m.Candidate(transaction=m.TransactionOut.model_validate(t), first_image_id=first.id, decision=d.decision, reason=d.reason,
                                visual_similarity=d.visual_similarity, plate_similarity=d.plate_similarity)))
    return [c for _, c in sorted(out, key=lambda x: x[0])[:8]]


# ---------------------------------------------------------------- comparison

@router.post("/compare", response_model=m.MatchDetail, status_code=201)
def compare(body: m.CompareIn, s: Session = Db, who: str = Operator, app=State):
    if body.first_image_id == body.second_image_id:
        raise AppError(422, "SAME_PHOTO", "Choose two different photos.")
    match = compare_rows(s, app, image_or_404(s, body.first_image_id), image_or_404(s, body.second_image_id))
    s.commit()
    return match


@router.get("/matches", response_model=m.Page[m.MatchDetail])
def list_matches(s: Session = Db, who: str = Operator, checked: bool | None = None, day: dt.date | None = None, page: PageNo = 1):
    query = select(Match).order_by(Match.id.desc())
    if checked is not None:
        query = query.where(Match.truth_same.is_not(None) if checked else Match.truth_same.is_(None))
    if day:
        query = query.where(Match.created_at >= midnight(day), Match.created_at < midnight(day + dt.timedelta(1)))
    rows, info = paged(s, query, page, 12)
    return {"items": rows, **info}


@router.get("/matches/{key}", response_model=m.MatchDetail)
def get_match(key: int, s: Session = Db, who: str = Operator):
    if (row := s.get(Match, key)) is None:
        raise not_found("comparison")
    return row


# ---------------------------------------------------------------- what a photo really shows

@router.post("/ground-truth/image", response_model=m.ImageOut)
def image_truth(body: m.ImageTruthIn, s: Session = Db, who: str = Operator):
    """The actual number and vehicle type, as checked by a person."""
    image = image_or_404(s, body.image_id)
    number = normalise(body.number)[:16]
    if body.readable and not number:
        raise AppError(422, "NO_NUMBER", "Type the number on the vehicle, or mark it as not readable.")
    new = {"number": number if body.readable else "", "readable": body.readable, "kind": body.kind, "operator": who}
    if image.truth is None:
        image.truth = ImageTruth(**new)
        audit(s, who, "CREATE", "actual", image.id, number=new["number"])
    else:
        audit(s, who, "UPDATE", "actual", image.id, number=[image.truth.number, new["number"]])
        for k, v in new.items():
            setattr(image.truth, k, v)
    s.commit()
    s.refresh(image)
    return image


@router.post("/ground-truth/match", response_model=m.MatchOut)
def match_truth(body: m.MatchTruthIn, s: Session = Db, who: str = Operator):
    """Whether two photos really show the same vehicle, as checked by a person."""
    if (row := s.get(Match, body.match_id)) is None:
        raise not_found("comparison")
    audit(s, who, "UPDATE", "match", row.id, truth_same=[str(row.truth_same), str(body.same)])
    row.truth_same, row.truth_by, row.truth_at = body.same, who, now()
    s.commit()
    return row


# ---------------------------------------------------------------- cameras

@router.get("/cameras")
def list_cameras(who: str = Operator, app=State):
    return {"cameras": app.cameras.names()}


@router.get("/cameras/{index}/frame")
def camera_frame(index: int, who: str = Operator, app=State):
    """A small picture of what the camera sees now."""
    return Response(jpeg(app.cameras.feed(index).frame(fresh=False), 960, 80), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/cameras/{index}/capture", response_model=m.ImageDetail, status_code=201)
def capture(index: int, s: Session = Db, who: str = Operator, app=State, stage: m.Stage = "TEST"):
    """Take a photo with a camera, and recognise it."""
    feed = app.cameras.feed(index)
    return _add(s, app, jpeg(feed.frame()), who, stage, feed.camera.name[:60], {}, True)
