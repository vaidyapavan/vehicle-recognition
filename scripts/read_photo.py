"""Read the number plates in photos. Run in `vrs`.

    python -I scripts/read_photo.py photo.jpg [more.jpg ...]

Prints one line of JSON per photo.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.anpr.pipeline import Anpr  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    bad = 0
    with Anpr.from_config() as anpr:
        for path in sys.argv[1:]:
            img = cv2.imread(path)
            if img is None:
                print(json.dumps({"photo": path, "error": "cannot open"}))
                bad += 1
                continue
            print(json.dumps({"photo": path, "plates": [asdict(p) for p in anpr(img).plates]}), flush=True)
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
