"""The models, loaded once and used by one photo at a time."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as Late
from dataclasses import dataclass, field

import numpy as np

from src.api.errors import AppError

log = logging.getLogger("vrs.ai")
GPU_LIMIT_MB = 6000     # the GPU is shared with other services


@dataclass(frozen=True)
class Seen:
    """What the models found in a photo, ready for the database."""

    number: str = ""
    raw: str = ""
    confidence: float = 0.0
    valid: bool = False
    trusted: bool = False
    plate_box: list[int] | None = None
    vehicle_kind: str = ""
    vehicle_confidence: float = 0.0
    vehicle_box: list[int] | None = None
    problems: list[str] = field(default_factory=list)
    looks: bytes | None = None
    model: str = ""
    ms: int = 0


def problems(image: np.ndarray, number: str, valid: bool, vehicle: bool) -> list[str]:
    """What is wrong with a photo, so that the operator knows what to do about it."""
    out = []
    small = image[::8, ::8]
    if small.std() < 10:
        out.append("blocked")           # one flat colour: a covered lens or a dead camera
    elif small.mean() < 25:
        out.append("too_dark")
    if not vehicle:
        out.append("no_vehicle")
    if not number:
        out.append("no_plate")
    elif not valid:
        out.append("bad_number")
    return out


def _load_matcher():
    import torch

    from src.matching.compare import VehicleMatcher

    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_LIMIT_MB / total))
    matcher = VehicleMatcher.from_config()
    # Every model is slow on its first photo. A blank one has no plate or vehicle in it, so those are tried separately.
    blank = np.full((720, 1280, 3), 128, np.uint8)
    for _ in range(2):
        matcher.look(blank)
        matcher.anpr.read_crops([blank[:100, :300]])
        matcher.embedder([blank, blank])
    return matcher


class Recogniser:
    """Runs the models in one thread. Photos wait their turn, and are refused when too many are waiting."""

    def __init__(self, load: Callable = _load_matcher, max_waiting: int = 12, timeout: float = 45) -> None:
        self._load, self._max, self._timeout = load, max_waiting, timeout
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="models")
        self._waiting, self._lock = 0, threading.Lock()
        self._matcher = None
        self.state, self.error = "stopped", ""
        self.model = ""

    def start(self) -> None:
        self.state = "loading"
        self._pool.submit(self._start)

    def _start(self) -> None:
        try:
            self._matcher = self._load()
            self.model = getattr(self._matcher, "name", "matcher")
            self.state, self.error = "ready", ""
        except Exception as e:
            log.exception("the models did not load")
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"

    def stop(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._matcher is not None:
            self._matcher.close()
        self.state = "stopped"

    def wait(self, seconds: float = 180) -> bool:
        end = time.monotonic() + seconds
        while self.state == "loading" and time.monotonic() < end:
            time.sleep(0.1)
        return self.state == "ready"

    def _ready(self):
        if self.state == "loading":
            raise AppError(503, "MODELS_LOADING", "The system is still starting. Try again in a minute.")
        if self.state != "ready":
            raise AppError(503, "MODELS_FAILED", "The recognition models are not running. Restart the application.")
        return self._matcher

    def look(self, image: np.ndarray) -> Seen:
        """Find and read the plate, and find the vehicle."""
        self._ready()
        with self._lock:
            if self._waiting >= self._max:
                raise AppError(503, "BUSY", "The system is busy with other photos. Try again in a few seconds.")
            self._waiting += 1
        job: Future = self._pool.submit(self._look, image)
        job.add_done_callback(self._done)
        try:
            return job.result(self._timeout)
        except Late as e:
            job.cancel()
            raise AppError(504, "TOO_SLOW", "The photo took too long to process. Try again.") from e
        except AppError:
            raise
        except Exception as e:
            log.exception("a photo could not be processed")
            if "out of memory" in str(e).lower():
                raise AppError(503, "GPU_FULL", "The graphics card has no free memory. Try again in a minute.") from e
            if type(e).__name__ == "OcrError":
                raise AppError(503, "READER_FAILED", "The number reader stopped and is restarting. Try again.") from e
            raise AppError(500, "RECOGNITION_FAILED", "The photo could not be processed. Try another photo.") from e

    def _done(self, _: Future) -> None:
        with self._lock:
            self._waiting -= 1

    def _look(self, image: np.ndarray) -> Seen:
        start = time.perf_counter()
        photo = self._matcher.look(image)
        ms = round((time.perf_counter() - start) * 1000)
        p, v = photo.plate, photo.vehicle
        looks = None if photo.vector is None else np.asarray(photo.vector, np.float32).tobytes()
        number, valid = (p.text, p.is_valid_format) if p else ("", False)
        return Seen(number[:32], (p.raw_text if p else "")[:200], float(p.confidence) if p else 0.0, valid, p.trusted if p else False,
                    [round(x) for x in p.box] if p else None, v.kind if v else "", round(float(v.confidence), 3) if v else 0.0,
                    [round(x) for x in v.box] if v else None, problems(image, number, valid, v is not None), looks, self.model, ms)

    def judge(self, first: Seen, second: Seen):
        """Whether two photos show the same vehicle. Takes database rows too."""
        from src.matching.decide import PlateReading

        m, visual = self._ready(), None
        if first.looks and second.looks and first.model == second.model == self.model:
            a, b = (np.frombuffer(x.looks, np.float32).astype(np.float64) for x in (first, second))
            visual = m.alike(a, b)
        readings = (PlateReading(x.number, x.confidence, x.valid, x.trusted) for x in (first, second))
        return m.decide(*readings, visual)

    def gpu_mb(self) -> int:
        """Graphics memory used by this application, counting its number reader."""
        import os
        import subprocess

        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            mine = {os.getpid()}
            reader = getattr(getattr(getattr(self._matcher, "anpr", None), "reader", None), "_proc", None)
            if reader is not None:
                mine.add(reader.pid)
            return sum(int(m) for pid, m in (ln.split(",") for ln in out.splitlines() if "," in ln) if int(pid) in mine)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0
