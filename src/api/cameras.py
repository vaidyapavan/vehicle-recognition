"""Cameras: network (RTSP), USB, or a video or photo file for testing."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from src.api.errors import AppError
from src.config import Camera

IDLE_S = 30         # let go of a camera nobody is watching


class Feed:
    """Reads a camera in the background, so that a photo is always the newest frame and not one from a buffer."""

    def __init__(self, camera: Camera, wait: float = 8) -> None:
        self.camera, self._wait = camera, wait
        self._frame: np.ndarray | None = None
        self._taken = self._asked = 0.0
        self._error = ""
        self._thread: threading.Thread | None = None
        self._ready = threading.Condition()

    def frame(self, fresh: bool = True) -> np.ndarray:
        """The picture now. With fresh=False, one up to a second old will do."""
        with self._ready:
            asked = self._asked = time.monotonic()
            if self._thread is None or not self._thread.is_alive():
                self._error = ""
                self._thread = threading.Thread(target=self._run, daemon=True, name=f"camera {self.camera.name}")
                self._thread.start()
            since = asked if fresh else asked - 1
            if not self._ready.wait_for(lambda: self._taken > since or self._error, self._wait) or self._error:
                raise AppError(503, "CAMERA_OFFLINE", f"The camera {self.camera.name} is not answering. Check its power and "
                               "cable, or upload a photo instead.")
            return self._frame.copy()

    def close(self, seconds: float = 8) -> None:
        """Stop reading. Python must not exit while a thread is inside the video library, because that crashes."""
        self._asked = float("-inf")
        if self._thread is not None:
            self._thread.join(seconds)

    def _run(self) -> None:
        src = self.camera.source
        is_file = isinstance(src, str) and "://" not in src
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")
        cap = None
        try:
            if is_file and not Path(src).exists():
                return self._fail("no such file")
            still = cv2.imread(src) if is_file else None
            cap = None if still is not None else cv2.VideoCapture(src)
            if cap is not None and not cap.isOpened():
                return self._fail("could not open")
            misses = 0
            while time.monotonic() - self._asked < IDLE_S:
                ok, img = (True, still) if cap is None else cap.read()
                if not ok:
                    misses += 1
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if misses > 5:
                        return self._fail("stopped sending")
                    continue
                misses = 0
                with self._ready:
                    self._frame, self._taken = img, time.monotonic()
                    self._ready.notify_all()
                if is_file:
                    time.sleep(0.1)
        except cv2.error as e:
            self._fail(str(e))
        finally:
            if cap is not None:
                cap.release()

    def _fail(self, why: str) -> None:
        with self._ready:
            self._error = why
            self._ready.notify_all()


class Cameras:
    def __init__(self, cameras: tuple[Camera, ...]) -> None:
        self._feeds = [Feed(c) for c in cameras]

    def names(self) -> list[str]:
        return [f.camera.name for f in self._feeds]     # never the address, which can hold a password

    def close(self) -> None:
        for f in self._feeds:
            f.close()

    def feed(self, index: int) -> Feed:
        if not 0 <= index < len(self._feeds):
            raise AppError(404, "NOT_FOUND", "There is no such camera.")
        return self._feeds[index]


def jpeg(image: np.ndarray, width: int | None = None, quality: int = 95) -> bytes:
    if width and image.shape[1] > width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
