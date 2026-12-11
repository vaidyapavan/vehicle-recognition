"""What the API accepts and returns."""
from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from src.anpr.plate_format import normalise

Kind = Literal["truck", "bus", "car", "motorcycle", "tractor", "other"]
Stage = Literal["FIRST", "SECOND", "TEST"]
Status = Literal["OPEN", "COMPLETED", "CANCELLED"]
Light = Literal["", "day", "evening", "night", "harsh sun", "rain", "fog or dust"]
Angle = Literal["", "straight", "angled", "steep"]
Movement = Literal["", "stopped", "slow", "fast"]


def _number(v: str) -> str:
    v = normalise(v)
    # Tractors and temporary numbers do not follow the standard pattern, so a number only has to look like one.
    if not 4 <= len(v) <= 12 or not any(c.isdigit() for c in v):
        raise ValueError("Enter a vehicle number, such as MH12AB1234.")
    return v


def _text(size: int):
    return Annotated[str, StringConstraints(strip_whitespace=True, max_length=size)]


Number = Annotated[str, Field(max_length=40), AfterValidator(_number)]
Weight = Annotated[Decimal, Field(gt=0, le=200_000, max_digits=9, decimal_places=1)]


class In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    pages: int


Username = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, max_length=30)]


def _username(v: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,29}", v):
        raise ValueError("Use 3 to 30 letters, numbers, dots or dashes, with no spaces.")
    return v


def _new_password(v: str) -> str:
    if len(v) < 8:
        raise ValueError("Use at least 8 characters.")
    return v


class SignIn(In):
    username: Username
    password: Annotated[str, Field(max_length=200)]


class SignUp(In):
    username: Annotated[Username, AfterValidator(_username)]
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    password: Annotated[str, Field(max_length=200), AfterValidator(_new_password)]


# ---- vehicles

class VehicleIn(In):
    number: Number
    kind: Kind = "truck"
    owner: _text(120) = ""
    transporter: _text(120) = ""
    phone: Annotated[str, StringConstraints(strip_whitespace=True, max_length=20, pattern=r"^[0-9+() -]*$")] = ""
    colour: _text(40) = ""
    notes: _text(2000) = ""


class VehicleEdit(VehicleIn):
    version: int


class VehicleOut(Out):
    id: int
    number: str
    kind: str
    owner: str
    transporter: str
    phone: str
    colour: str
    notes: str
    version: int
    created_at: dt.datetime
    updated_at: dt.datetime


class VehicleRow(VehicleOut):
    visits: int = 0
    last_visit: dt.datetime | None = None


# ---- photos

class RecognitionOut(Out):
    number: str
    raw: str
    confidence: float
    valid: bool
    trusted: bool
    plate_box: list[int] | None
    vehicle_kind: str
    vehicle_confidence: float
    vehicle_box: list[int] | None
    problems: list[str]
    ms: int


class TruthOut(Out):
    number: str
    readable: bool
    kind: str
    operator: str
    created_at: dt.datetime


class ImageOut(Out):
    id: int
    created_at: dt.datetime
    transaction_id: int | None
    stage: str
    sha256: str
    bytes: int
    width: int
    height: int
    source: str
    operator: str
    conditions: dict
    recognition: RecognitionOut | None
    truth: TruthOut | None


class ImageDetail(ImageOut):
    vehicle: VehicleOut | None = None       # from the master, if the number is in it
    open_transaction: int | None = None     # a transaction waiting for this number's second weight


class ConditionsIn(In):
    light: Light = ""
    angle: Angle = ""
    movement: Movement = ""


class ImageTruthIn(In):
    """What the photo really shows. An empty `kind` means the vehicle type was not checked."""

    image_id: int
    number: Annotated[str, Field(max_length=40)] = ""
    readable: bool = True
    kind: Literal["", "none", "truck", "bus", "car", "motorcycle", "tractor", "other"] = ""


class MatchTruthIn(In):
    match_id: int
    same: bool


# ---- comparisons

class MatchOut(Out):
    id: int
    created_at: dt.datetime
    transaction_id: int | None
    first_image_id: int
    second_image_id: int
    decision: str
    confidence: float
    plate_similarity: float | None
    visual_similarity: float | None
    reason: str
    warning: str
    fraud_alert: bool
    ms: int
    truth_same: bool | None
    truth_by: str


class MatchDetail(MatchOut):
    first_image: ImageOut
    second_image: ImageOut


class CompareIn(In):
    first_image_id: int
    second_image_id: int


class CompareSecond(In):
    image_id: int


# ---- transactions

class FirstIn(In):
    image_id: int | None = None
    weight: Weight


class TransactionIn(In):
    number: Number
    material: _text(80) = ""
    notes: _text(2000) = ""
    first: FirstIn | None = None


class SecondIn(In):
    image_id: int | None = None
    weight: Weight
    same: bool | None = Field(None, description="The operator's own decision, needed when the system is not sure")


class TransactionEdit(In):
    number: Number
    material: _text(80) = ""
    notes: _text(2000) = ""
    first_weight: Weight | None = None
    second_weight: Weight | None = None
    cancelled: bool = False
    version: int


class TransactionOut(Out):
    id: int
    vehicle_id: int | None
    number: str
    status: str
    first_weight: Decimal | None
    second_weight: Decimal | None
    net_weight: Decimal | None
    first_at: dt.datetime | None
    second_at: dt.datetime | None
    material: str
    operator: str
    notes: str
    version: int
    created_at: dt.datetime
    updated_at: dt.datetime


class TransactionDetail(TransactionOut):
    vehicle: VehicleOut | None
    images: list[ImageOut]
    matches: list[MatchOut]


class Candidate(BaseModel):
    """An open transaction that a second-weight photo may belong to."""

    transaction: TransactionOut
    first_image_id: int | None
    decision: str
    reason: str
    visual_similarity: float | None
    plate_similarity: float | None


# ---- the test

class TestDates(In):
    start: dt.date


class ReportIn(In):
    kind: Literal["daily", "recognition", "comparison", "number", "crud", "final"]
    day: dt.date | None = None
