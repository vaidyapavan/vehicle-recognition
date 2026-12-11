"""OCR helper process, run by ocr_client.py in the `vrs-ocr` environment. Serves images from stdin until it closes.

PaddleOCR and the detector need conflicting packages, so they cannot share a process. A message is a 4-byte length, that
much JSON, and then (requests only) the raw pixels of every image.

Request:  {"shapes": [[h, w, 3], ...]} + pixels
Reply:    {"ready": true} once at the start, then {"lines": [[[text, conf, quad], ...], ...]} or {"error": "..."}
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) < n:
        raise EOFError
    return data


def main() -> int:
    # Libraries print to stdout. Keep the real one for replies and send everything else to stderr.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    source = sys.stdin.buffer

    def reply(msg: dict) -> None:
        body = json.dumps(msg).encode()
        out.write(struct.pack(">I", len(body)) + body)
        out.flush()

    sys.path.insert(0, str(ROOT))
    import numpy as np

    from src.anpr.paddle_reader import PaddleReader

    reader = PaddleReader()
    reader.read([np.full((96, 320, 3), 200, np.uint8)])     # the first call is slow; get it over with
    reply({"ready": True})
    while True:
        try:
            (n,) = struct.unpack(">I", read_exact(source, 4))
            shapes = json.loads(read_exact(source, n))["shapes"]
            images = [np.frombuffer(read_exact(source, h * w * c), np.uint8).reshape(h, w, c).copy()
                      for h, w, c in shapes]
        except EOFError:
            return 0
        try:
            lines = reader.read(images) if images else []
            reply({"lines": [[[ln.text, ln.conf, ln.quad] for ln in ls] for ls in lines]})
        except Exception as e:  # noqa: BLE001 - report it to the caller and keep serving
            reply({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    raise SystemExit(main())
