"""Compare a first-weight photo with a second-weight photo.

    with VehicleMatcher.from_config() as matcher:
        result = matcher.compare(img1, img2)
        print(result.decision.decision, result.decision.reason)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.anpr.pipeline import Anpr, AnprResult, PlateResult
from src.detection.vehicle_detector import Vehicle, VehicleDetector, main_vehicle
from src.matching.calibrate import Calibration
from src.matching.crops import crops
from src.matching.decide import Decision, PlateReading, Thresholds, decide

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Photo:
    """Everything found in one photo."""

    plate: PlateResult | None
    vehicle: Vehicle | None
    vector: np.ndarray | None       # what the vehicle looks like. None if there is no vehicle
    anpr: AnprResult

    @property
    def reading(self) -> PlateReading:
        p = self.plate
        return PlateReading(p.text, p.confidence, p.is_valid_format, p.trusted) if p else PlateReading()


@dataclass(frozen=True)
class Comparison:
    first: Photo
    second: Photo
    decision: Decision


class VehicleMatcher:
    """The models are passed in, so that the logic can be tested without a GPU."""

    def __init__(self, anpr: Anpr, vehicles, embedder, calibration: Calibration, thresholds: Thresholds,
                 name: str = "matcher") -> None:
        self.name = name
        self.anpr, self.vehicles, self.embedder = anpr, vehicles, embedder
        self.calibration, self.thresholds = calibration, thresholds

    @classmethod
    def from_config(cls, anpr_config: str | Path = ROOT / "configs/anpr.yaml",
                    config: str | Path = ROOT / "configs/matching.yaml") -> VehicleMatcher:
        import yaml

        from src.matching.embed import load

        cfg = yaml.safe_load(Path(config).read_text())
        folder = ROOT / cfg["matcher"]
        info = json.loads((folder / "model.json").read_text())
        cal = Calibration.load(folder / "calibration.npz")
        return cls(Anpr.from_config(anpr_config), VehicleDetector(ROOT / cfg["vehicle_model"], cfg["vehicle_confidence"]),
                   load(cal.model), cal, Thresholds(info["same_at"], info["different_at"]),
                   f"{info['name']}_v{info['version']}")

    def look(self, image: np.ndarray) -> Photo:
        """Find and read the plate, find the vehicle, and describe what it looks like."""
        anpr = self.anpr(image)
        # A plate that could not be read still shows where the vehicle's front is.
        plate = anpr.best
        vehicle = main_vehicle(self.vehicles(image), plate.box if plate else None)
        vector = None
        if vehicle is not None:
            part = crops(image, vehicle.box, plate.box if plate else None)
            vector = self.calibration.vectors(np.concatenate(self.embedder([part["whole"], part["front"]]), 0))
        return Photo(plate, vehicle, vector, anpr)

    def alike(self, first: np.ndarray, second: np.ndarray) -> float:
        """Probability that two vehicles are the same, from looks alone."""
        return float(self.calibration.probability(float(first @ second)))

    def decide(self, first: PlateReading, second: PlateReading, visual: float | None) -> Decision:
        return decide(first, second, visual, self.thresholds)

    def judge(self, first: Photo, second: Photo) -> Comparison:
        visual = None
        if first.vector is not None and second.vector is not None:
            visual = self.alike(first.vector, second.vector)
        return Comparison(first, second, self.decide(first.reading, second.reading, visual))

    def compare(self, img1: np.ndarray, img2: np.ndarray) -> Comparison:
        """Whether two BGR photos show the same vehicle."""
        return self.judge(self.look(img1), self.look(img2))

    def close(self) -> None:
        self.anpr.close()

    def __enter__(self) -> VehicleMatcher:
        return self

    def __exit__(self, *_) -> None:
        self.close()
