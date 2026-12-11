"""Photos on disk. The database records where each one is, with a checksum to prove it has not changed."""
from __future__ import annotations

import hashlib
import io
import uuid
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as Pil

from src.api.errors import AppError

TYPES = {"JPEG": ("image/jpeg", "jpg"), "PNG": ("image/png", "png"), "WEBP": ("image/webp", "webp")}
MAX_PIXELS = 60_000_000
MIN_SIDE = 64
THUMB = 480


@dataclass(frozen=True)
class Stored:
    path: str           # relative to the photo folder
    sha256: str
    bytes: int
    width: int
    height: int
    media_type: str


def read_upload(data: bytes, max_mb: int) -> tuple[np.ndarray, str]:
    """Check that an upload is really a photo and decode it. Returns the BGR image and its format."""
    if not data:
        raise AppError(422, "EMPTY_FILE", "The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise AppError(413, "TOO_LARGE", f"The photo is larger than {max_mb} MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Pil.open(io.BytesIO(data)) as im:      # reads the header only
                kind, (w, h) = im.format, im.size
    except Pil.DecompressionBombError as e:
        raise AppError(422, "BAD_SIZE", "The photo has too many pixels for the system to use.") from e
    except Exception as e:
        raise AppError(422, "NOT_A_PHOTO", "This file is not a photo the system can open. Use JPG, PNG or WebP.") from e
    if kind not in TYPES:
        raise AppError(422, "NOT_A_PHOTO", f"{kind} files are not supported. Use JPG, PNG or WebP.")
    if w * h > MAX_PIXELS or min(w, h) < MIN_SIDE:
        raise AppError(422, "BAD_SIZE", f"The photo is {w} by {h} pixels, which the system cannot use.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise AppError(422, "NOT_A_PHOTO", "The photo is damaged and cannot be opened.")
    return image, kind


class PhotoStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def save(self, data: bytes, image: np.ndarray, kind: str, day: date) -> Stored:
        media, ext = TYPES[kind]
        name = f"{day:%Y-%m-%d}/{uuid.uuid4().hex}.{ext}"
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")     # so that a crash cannot leave half a photo behind
        tmp.write_bytes(data)
        tmp.rename(path)
        h, w = image.shape[:2]
        s = min(1.0, THUMB / max(h, w))
        small = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(self.thumb(name)), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Stored(name, hashlib.sha256(data).hexdigest(), len(data), w, h, media)

    def file(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file():
            raise AppError(410, "FILE_MISSING", "The photo file is missing from the disk.")
        return path

    def thumb(self, name: str) -> Path:
        return (self.root / name).with_suffix(".thumb.jpg")

    def load(self, name: str) -> np.ndarray:
        image = cv2.imread(str(self.file(name)), cv2.IMREAD_COLOR)
        if image is None:
            raise AppError(410, "FILE_MISSING", "The photo file is damaged.")
        return image

    def checksum(self, name: str) -> str:
        return hashlib.sha256(self.file(name).read_bytes()).hexdigest()

    def delete(self, name: str) -> None:
        for p in (self.root / name, self.thumb(name)):
            p.unlink(missing_ok=True)
