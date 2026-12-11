"""Photos: save, recognise and compare. Used by several routes."""
from __future__ import annotations

import time
from dataclasses import asdict

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from src.api.common import audit, now
from src.api.errors import not_found
from src.api.store import read_upload
from src.db.models import Image, Match, Recognition


def image_or_404(s: Session, key: int) -> Image:
    if (row := s.get(Image, key)) is None:
        raise not_found("photo")
    return row


def save_photo(s: Session, app, data: bytes, who: str, stage: str, source: str, conditions: dict) -> tuple[Image, object]:
    """Store a photo. Returns its row, and the decoded picture."""
    picture, kind = read_upload(data, app.settings.max_image_mb)
    stored = app.store.save(data, picture, kind, now().date())
    try:
        row = Image(**asdict(stored), stage=stage, source=source, operator=who, conditions={k: v for k, v in conditions.items() if v})
        s.add(row)
        s.flush()
        audit(s, who, "CREATE", "photo", row.id)
        s.commit()
    except Exception:
        app.store.delete(stored.path)
        raise
    return row, picture


def recognise(s: Session, app, image: Image, picture=None) -> Recognition:
    """Run the models on a photo and save what they found, replacing any earlier result."""
    seen = app.ai.look(picture if picture is not None else app.store.load(image.path))
    if image.recognition is None:
        image.recognition = Recognition(**asdict(seen))
    else:
        for k, v in asdict(seen).items():
            setattr(image.recognition, k, v)
    s.commit()
    return image.recognition


def recognised(s: Session, app, image: Image) -> Recognition:
    """What the models found in a photo. Looks again if it was never done, or was done with another model."""
    r = image.recognition
    return r if r is not None and r.model == app.ai.model else recognise(s, app, image)


def compare_rows(s: Session, app, first: Image, second: Image, transaction_id: int | None = None) -> Match:
    """Compare two stored photos. The same two photos are compared once, so that accuracy counts each pair once."""
    same_pair = or_((Match.first_image_id == first.id) & (Match.second_image_id == second.id),
                    (Match.first_image_id == second.id) & (Match.second_image_id == first.id))
    if found := s.scalar(select(Match).where(same_pair).order_by(Match.id.desc()).limit(1)):
        if transaction_id and found.transaction_id is None:
            found.transaction_id = transaction_id
        return found
    a, b = recognised(s, app, first), recognised(s, app, second)
    start = time.perf_counter()
    d = app.ai.judge(a, b)
    ms = a.ms + b.ms + round((time.perf_counter() - start) * 1000)
    row = Match(transaction_id=transaction_id, first_image_id=first.id, second_image_id=second.id, decision=d.decision,
                confidence=d.confidence, plate_similarity=d.plate_similarity, visual_similarity=d.visual_similarity,
                reason=d.reason, warning=d.warning, fraud_alert=d.fraud_alert, ms=ms)
    s.add(row)
    s.flush()
    return row
