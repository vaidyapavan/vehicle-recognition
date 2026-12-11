"""Use PaddleOCR from another environment, through the helper process in ocr_worker.py."""
from __future__ import annotations

import json
import os
import selectors
import struct
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.anpr.lines import TextLine

ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("ocr_worker.py")


class OcrError(RuntimeError):
    """The OCR helper failed. The photo can be retried; the helper is restarted on the next call."""


class OcrClient:
    """Start the helper on first use, and restart it if it dies. Safe to share between threads."""

    def __init__(self, python: str | Path, log: str | Path = ROOT / "logs/ocr_worker.log", start_timeout: float = 120,
                 timeout: float = 30, command: Sequence[str] | None = None) -> None:
        self._command = list(command or [str(python), "-I", str(WORKER)])
        self._log, self._start_timeout, self._timeout = Path(log), start_timeout, timeout
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        with self._lock:
            self._ensure()

    def read(self, images: Sequence[np.ndarray]) -> list[list[TextLine]]:
        """Text lines in each image (BGR, 8 bits)."""
        if not images:
            return []
        for im in images:
            if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or not im.size:
                raise ValueError(f"expected an 8-bit colour image, got {im.dtype} {im.shape}")
        head = json.dumps({"shapes": [im.shape for im in images]}).encode()
        payload = struct.pack(">I", len(head)) + head + b"".join(np.ascontiguousarray(im).tobytes() for im in images)
        with self._lock:
            self._ensure()
            try:
                self._send(payload)
                msg = self._receive(self._timeout)
            except (OSError, EOFError, TimeoutError) as e:
                self._kill()
                raise OcrError(f"OCR helper stopped ({type(e).__name__}). See {self._log}") from e
        if "error" in msg:
            raise OcrError(msg["error"])
        return [[TextLine(t, c, tuple(map(tuple, quad))) for t, c, quad in lines] for lines in msg["lines"]]

    def close(self) -> None:
        with self._lock:
            self._kill()

    def __enter__(self) -> OcrClient:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _ensure(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._kill()
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with self._log.open("ab") as log:
            self._proc = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                          cwd=ROOT, env={**os.environ, "PYTHONNOUSERSITE": "1"})
        try:
            self._receive(self._start_timeout)
        except (OSError, EOFError, TimeoutError) as e:
            self._kill()
            raise OcrError(f"OCR helper did not start ({type(e).__name__}). See {self._log}") from e

    def _send(self, payload: bytes) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()

    def _receive(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        (n,) = struct.unpack(">I", self._read_exact(4, deadline))
        return json.loads(self._read_exact(n, deadline))

    def _read_exact(self, n: int, deadline: float) -> bytes:
        assert self._proc and self._proc.stdout
        fd, data = self._proc.stdout.fileno(), b""
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while len(data) < n:
                if not sel.select(max(0.0, deadline - time.monotonic())):
                    raise TimeoutError
                chunk = os.read(fd, n - len(data))
                if not chunk:
                    raise EOFError
                data += chunk
        return data

    def _kill(self) -> None:
        if self._proc is None:
            return
        for pipe in (self._proc.stdin, self._proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass
        self._proc.kill()
        self._proc.wait()
        self._proc = None
