"""Run the trained plate detector on an image, the same way in evaluation and in production."""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIZE = 640
# Without a grey margin the detector draws boxes 1 to 2 pixels too large on every side (measured on validation).
BORDER = 16
GREY = 114


@dataclass
class Fit:
    """How an image was placed on the network's canvas."""

    scale: float
    dx: int
    dy: int

    def to_image(self, boxes: np.ndarray, width: int, height: int) -> np.ndarray:
        out = (np.asarray(boxes, dtype=np.float64).reshape(-1, 4) - [self.dx, self.dy, self.dx, self.dy]) / self.scale
        out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
        out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
        return out


def fit_to_canvas(img: np.ndarray, size: int = SIZE, border: int = BORDER) -> tuple[np.ndarray, Fit]:
    """Scale the image to a square canvas with a grey margin on every side."""
    h, w = img.shape[:2]
    scale = (size - 2 * border) / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), GREY, np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = img
    return canvas, Fit(scale, dx, dy)


class PlateDetector:
    """The trained plate detector. Uses the TensorRT build if there is one, and PyTorch otherwise."""

    def __init__(self, weights: str | Path, confidence: float) -> None:
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ.setdefault("MPLBACKEND", "Agg")
        from ultralytics import YOLO

        self.confidence = confidence
        self._fast = {} if str(weights).endswith(".engine") else {"quantize": 16}
        self._model = YOLO(str(weights), task="detect")
        self._lock = threading.Lock()
        self(np.zeros((SIZE, SIZE, 3), np.uint8))       # load onto the GPU now rather than on the first photo

    @classmethod
    def load(cls, folder: str | Path, engine: bool = True) -> PlateDetector:
        folder = Path(folder)
        info = json.loads((folder / "model.json").read_text())
        fast = folder / info["tensorrt"]
        return cls(fast if engine and fast.exists() else folder / info["pytorch"], info["confidence"])

    def __call__(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], float]]:
        canvas, fit = fit_to_canvas(image)
        with self._lock:
            r = self._model.predict(canvas, conf=self.confidence, iou=0.7, imgsz=SIZE, device=0, verbose=False,
                                    **self._fast)[0]
        h, w = image.shape[:2]
        boxes = fit.to_image(r.boxes.xyxy.cpu().numpy(), w, h)
        return [(tuple(float(v) for v in b), float(c)) for b, c in zip(boxes, r.boxes.conf.cpu().numpy())]
