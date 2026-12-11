"""PaddleOCR wrapped as an orientation.OcrFn. Import only in the `vrs-ocr` environment."""
from __future__ import annotations

import os

# The GPU is shared. Must be set before paddle is imported.
os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.1")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")

import numpy as np  # noqa: E402

from src.dataprep import orientation as ori  # noqa: E402


def make_ocr() -> ori.OcrFn:
    import logging

    from paddleocr import PaddleOCR

    engine = PaddleOCR(device="gpu:0", lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False,
                       use_textline_orientation=False)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    def run(images):
        out = []
        for res in engine.predict(list(images)):
            lines = []
            for text, conf, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
                p = np.asarray(poly, dtype=np.float32)
                # Upright bounds, not the polygon's own sides: on a tilted plate the engine may start the corner
                # list anywhere, and then a vertical line passes for a horizontal one.
                (x0, y0), (x1, y1) = p.min(0), p.max(0)
                lines.append(ori.Line(text, float(conf), float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
            out.append(lines)
        return out

    return run
