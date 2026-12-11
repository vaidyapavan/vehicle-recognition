"""The database tables."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal

from sqlalchemy import (JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, LargeBinary, Numeric, String,
                        Text, func)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

KINDS = ("truck", "bus", "car", "motorcycle", "tractor", "other")
STAGES = ("FIRST", "SECOND", "TEST")
STATUSES = ("OPEN", "COMPLETED", "CANCELLED")
# Conditions the client asked to test under: lighting and weather, then angle, then movement.
CONDITIONS = {"light": ("day", "evening", "night", "harsh sun", "rain", "fog or dust"), "angle": ("straight", "angled", "steep"),
              "movement": ("stopped", "slow", "fast")}


class Base(DeclarativeBase):
    type_annotation_map = {dict: JSON, list: JSON, dt.datetime: DateTime(timezone=True)}


class Stamped:
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


class User(Base):
    """Someone who can sign in."""

    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now())
    username: Mapped[str] = mapped_column(String(30), unique=True)
    name: Mapped[str] = mapped_column(String(40))            # shown on the records they change
    password_hash: Mapped[str] = mapped_column(String(200))


class Vehicle(Stamped, Base):
    """Vehicle master."""

    __tablename__ = "vehicles"
    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)     # goes up on every change
    number: Mapped[str] = mapped_column(String(16), unique=True)
    kind: Mapped[str] = mapped_column(String(16), default="truck")
    owner: Mapped[str] = mapped_column(String(120), default="")
    transporter: Mapped[str] = mapped_column(String(120), default="")
    phone: Mapped[str] = mapped_column(String(20), default="")
    colour: Mapped[str] = mapped_column(String(40), default="")
    notes: Mapped[str] = mapped_column(Text, default="")
    __mapper_args__ = {"version_id_col": version}
    __table_args__ = (CheckConstraint("number <> ''"),)


class Transaction(Stamped, Base):
    """One visit to the weighbridge: a first weight, and later a second."""

    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    vehicle_id: Mapped[int | None] = mapped_column(ForeignKey("vehicles.id", ondelete="RESTRICT"), index=True)
    number: Mapped[str] = mapped_column(String(16), index=True)
    status: Mapped[str] = mapped_column(String(12), default="OPEN", index=True)
    first_weight: Mapped[Decimal | None] = mapped_column(Numeric(9, 1))      # kg
    second_weight: Mapped[Decimal | None] = mapped_column(Numeric(9, 1))
    first_at: Mapped[dt.datetime | None]
    second_at: Mapped[dt.datetime | None]
    material: Mapped[str] = mapped_column(String(80), default="")
    operator: Mapped[str] = mapped_column(String(60), default="")
    notes: Mapped[str] = mapped_column(Text, default="")
    vehicle: Mapped[Vehicle | None] = relationship()
    images: Mapped[list[Image]] = relationship(back_populates="transaction", order_by="Image.id")
    matches: Mapped[list[Match]] = relationship(back_populates="transaction", order_by="Match.id")
    __mapper_args__ = {"version_id_col": version}
    __table_args__ = (CheckConstraint("first_weight >= 0 AND second_weight >= 0"), CheckConstraint(f"status IN {STATUSES}"))

    @property
    def net_weight(self) -> Decimal | None:
        if self.first_weight is None or self.second_weight is None:
            return None
        return abs(self.first_weight - self.second_weight)


class Image(Base):
    """A stored photo. The file is under the images folder; this records where and what it is."""

    __tablename__ = "images"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), index=True)
    transaction_id: Mapped[int | None] = mapped_column(ForeignKey("transactions.id", ondelete="SET NULL"), index=True)
    stage: Mapped[str] = mapped_column(String(8), default="TEST")
    path: Mapped[str] = mapped_column(String(200), unique=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    bytes: Mapped[int]
    width: Mapped[int]
    height: Mapped[int]
    media_type: Mapped[str] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(60), default="upload")         # a camera's name, or "upload"
    operator: Mapped[str] = mapped_column(String(60), default="")
    conditions: Mapped[dict] = mapped_column(default=dict)                    # light, angle, movement
    transaction: Mapped[Transaction | None] = relationship(back_populates="images")
    recognition: Mapped[Recognition | None] = relationship(back_populates="image", cascade="all, delete-orphan")
    truth: Mapped[ImageTruth | None] = relationship(back_populates="image", cascade="all, delete-orphan")
    __table_args__ = (CheckConstraint(f"stage IN {STAGES}"),)


class Recognition(Base):
    """What the system saw in a photo."""

    __tablename__ = "recognitions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), unique=True)
    number: Mapped[str] = mapped_column(String(32), default="")
    raw: Mapped[str] = mapped_column(String(200), default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    valid: Mapped[bool] = mapped_column(Boolean, default=False)
    trusted: Mapped[bool] = mapped_column(Boolean, default=False)
    plate_box: Mapped[list | None]
    vehicle_kind: Mapped[str] = mapped_column(String(16), default="")         # empty if no vehicle was found
    vehicle_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    vehicle_box: Mapped[list | None]
    problems: Mapped[list] = mapped_column(default=list)                      # such as "no_plate"
    looks: Mapped[bytes | None] = mapped_column(LargeBinary)                  # the vehicle's looks as numbers, for comparing
    model: Mapped[str] = mapped_column(String(80), default="")                # `looks` can only be compared with the same model's
    ms: Mapped[int] = mapped_column(default=0)
    image: Mapped[Image] = relationship(back_populates="recognition")


class Match(Base):
    """A comparison of two photos."""

    __tablename__ = "matches"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), index=True)
    transaction_id: Mapped[int | None] = mapped_column(ForeignKey("transactions.id", ondelete="SET NULL"), index=True)
    first_image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    second_image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    decision: Mapped[str] = mapped_column(String(10))
    confidence: Mapped[float]
    plate_similarity: Mapped[float | None]
    visual_similarity: Mapped[float | None]
    reason: Mapped[str] = mapped_column(String(300))
    warning: Mapped[str] = mapped_column(String(300), default="")
    fraud_alert: Mapped[bool] = mapped_column(Boolean, default=False)
    ms: Mapped[int] = mapped_column(default=0)
    truth_same: Mapped[bool | None]                                           # what a person says
    truth_by: Mapped[str] = mapped_column(String(60), default="")
    truth_at: Mapped[dt.datetime | None]
    transaction: Mapped[Transaction | None] = relationship(back_populates="matches")
    first_image: Mapped[Image] = relationship(foreign_keys=[first_image_id])
    second_image: Mapped[Image] = relationship(foreign_keys=[second_image_id])


class ImageTruth(Base):
    """What a photo really shows, according to a person. Accuracy is measured against this."""

    __tablename__ = "image_truths"
    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), unique=True)
    number: Mapped[str] = mapped_column(String(16), default="")               # empty if it cannot be read
    readable: Mapped[bool] = mapped_column(Boolean, default=True)
    kind: Mapped[str] = mapped_column(String(16), default="")                 # empty if not checked, "none" if no vehicle
    operator: Mapped[str] = mapped_column(String(60), default="")
    created_at: Mapped[dt.datetime] = mapped_column(server_default=func.now())
    image: Mapped[Image] = relationship(back_populates="truth")


class Audit(Base):
    """Who changed what. Rows are only ever added."""

    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), index=True)
    operator: Mapped[str] = mapped_column(String(60), default="")
    action: Mapped[str] = mapped_column(String(10))                           # CREATE, UPDATE, DELETE
    entity: Mapped[str] = mapped_column(String(20))
    entity_id: Mapped[int]
    detail: Mapped[dict] = mapped_column(default=dict)
    __table_args__ = (Index("ix_audit_entity", "entity", "entity_id"),)


class RequestLog(Base):
    """Every call to the application, for speed, errors and uptime."""

    __tablename__ = "request_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), index=True)
    method: Mapped[str] = mapped_column(String(8))
    route: Mapped[str] = mapped_column(String(80))
    status: Mapped[int]
    code: Mapped[str] = mapped_column(String(40), default="")                 # the error code, if it failed
    ms: Mapped[float]


class Heartbeat(Base):
    """One row for each minute the application was up and able to recognise vehicles."""

    __tablename__ = "heartbeats"
    minute: Mapped[dt.datetime] = mapped_column(primary_key=True)
    gpu_mb: Mapped[int] = mapped_column(default=0)


class CrudRun(Base):
    """One run of the create, read, update and delete self-test."""

    __tablename__ = "crud_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[dt.datetime] = mapped_column(server_default=func.now(), index=True)
    operator: Mapped[str] = mapped_column(String(60), default="")
    passed: Mapped[int]
    failed: Mapped[int]
    checks: Mapped[list]


class Setting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
