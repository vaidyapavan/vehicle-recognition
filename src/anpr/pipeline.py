"""Number plates in a photo: find them, read them, check them.

    with Anpr.from_config() as anpr:
        result = anpr(image)        # BGR, as cv2.imread gives it
        print(result.text, result.confidence)
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from src.anpr.lines import TextLine
from src.anpr.preprocess import cut, readings
from src.anpr.reading import read_plate, settle

ROOT = Path(__file__).resolve().parents[2]


class Detector(Protocol):
    def __call__(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], float]]:
        """Boxes as x1, y1, x2, y2 in pixels, each with a confidence."""


class Reader(Protocol):
    def read(self, images: Sequence[np.ndarray]) -> list[list[TextLine]]: ...


@dataclass(frozen=True)
class PlateResult:
    """One plate in a photo."""

    box: tuple[float, float, float, float]
    detection_confidence: float
    text: str
    confidence: float       # 0 to 1, how far to trust `text`
    is_valid_format: bool
    trusted: bool           # valid and confident enough to use without a person checking
    raw_text: str           # what OCR saw, before any correction


@dataclass(frozen=True)
class AnprResult:
    """All plates in a photo, the one that matters most first."""

    plates: list[PlateResult] = field(default_factory=list)

    @property
    def best(self) -> PlateResult | None:
        return self.plates[0] if self.plates else None

    @property
    def text(self) -> str:
        return self.best.text if self.best else ""

    @property
    def confidence(self) -> float:
        return self.best.confidence if self.best else 0.0


class Anpr:
    """The detector and the OCR engine are passed in, so the logic can be tested without a GPU."""

    def __init__(self, detector: Detector, reader: Reader, trust_at: float = 0.5, max_plates: int = 4) -> None:
        self.detector, self.reader = detector, reader
        self.trust_at, self.max_plates = trust_at, max_plates

    @classmethod
    def from_config(cls, path: str | Path = ROOT / "configs/anpr.yaml") -> Anpr:
        import yaml

        from src.anpr.ocr_client import OcrClient
        from src.detection.plate_detector import PlateDetector

        cfg = yaml.safe_load(Path(path).read_text())
        reader = OcrClient(Path(cfg["ocr_python"]).expanduser(), timeout=cfg["ocr_timeout_s"])
        return cls(PlateDetector.load(ROOT / cfg["plate_model"]), reader, cfg["trust_at"], cfg["max_plates"])

    def __call__(self, image: np.ndarray) -> AnprResult:
        found = sorted(self.detector(image), key=lambda d: -d[1])[:self.max_plates]
        texts = self.read_crops([cut(image, box) for box, _ in found])
        plates = [PlateResult(tuple(box), conf, v.text, round(v.confidence, 3), v.valid,
                              v.valid and v.confidence >= self.trust_at, v.raw)
                  for (box, conf), v in zip(found, texts)]
        # The largest plate is the vehicle on the bridge; smaller ones are usually behind it. A plate that could be
        # read goes first all the same, because large detections without a number are often not plates.
        plates.sort(key=lambda p: (p.is_valid_format, (p.box[2] - p.box[0]) * (p.box[3] - p.box[1])), reverse=True)
        return AnprResult(plates)

    def read_crops(self, crops: Sequence[np.ndarray]):
        """Read plates that have already been cut out. Returns one reading.Verdict each."""
        if not crops:
            return []
        versions = [readings(c) for c in crops]
        lines = iter(self.reader.read([im for v in versions for im in v]))
        return [settle([read_plate(next(lines)) for _ in v]) for v in versions]

    def close(self) -> None:
        if hasattr(self.reader, "close"):
            self.reader.close()

    def __enter__(self) -> Anpr:
        return self

    def __exit__(self, *_) -> None:
        self.close()
