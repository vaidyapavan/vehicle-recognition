"""Find vehicles in a photo, with a detector trained on COCO."""
from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.detection.plate_detector import fit_to_canvas

KINDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Vehicle:
    box: Box
    kind: str
    confidence: float

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


class VehicleDetector:
    def __init__(self, weights: str | Path, confidence: float = 0.3, size: int = 640) -> None:
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ.setdefault("MPLBACKEND", "Agg")
        from ultralytics import YOLO

        self._model, self._confidence, self._size = YOLO(str(weights)), confidence, size
        self._lock = threading.Lock()
        self(np.zeros((size, size, 3), np.uint8))

    def __call__(self, image: np.ndarray) -> list[Vehicle]:
        canvas, fit = fit_to_canvas(image, self._size)
        with self._lock:
            # One box per vehicle: without agnostic_nms a pickup can come back as both a car and a truck.
            r = self._model.predict(canvas, conf=self._confidence, iou=0.6, imgsz=self._size, device=0, verbose=False,
                                    classes=list(KINDS), agnostic_nms=True, quantize=16)[0]
        h, w = image.shape[:2]
        boxes = fit.to_image(r.boxes.xyxy.cpu().numpy(), w, h)
        return [Vehicle(tuple(float(v) for v in b), KINDS[int(k)], float(c))
                for b, k, c in zip(boxes, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def main_vehicle(vehicles: Sequence[Vehicle], plate: Box | None = None) -> Vehicle | None:
    """The vehicle being weighed: the one carrying the plate, or the largest one if no plate was found."""
    if plate is not None:
        x, y = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
        holding = [v for v in vehicles if v.box[0] <= x <= v.box[2] and v.box[1] <= y <= v.box[3] and
                   v.area > 4 * (plate[2] - plate[0]) * (plate[3] - plate[1])]
        if holding:
            # Boxes overlap when one vehicle stands behind another. The plate belongs to the smaller, nearer one.
            return min(holding, key=lambda v: v.area)
    return max(vehicles, key=lambda v: v.area, default=None)
