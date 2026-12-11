"""PaddleOCR. Import only in the `vrs-ocr` environment."""
from __future__ import annotations

import os

# The GPU is shared. Must be set before paddle is imported.
os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.1")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "4096")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import logging  # noqa: E402
from collections.abc import Sequence  # noqa: E402

import numpy as np  # noqa: E402

from src.anpr.lines import TextLine  # noqa: E402


class PaddleReader:
    """Finds text lines and reads them (`read`), or reads images that are already one line (`read_single`)."""

    def __init__(self, device: str = "gpu:0", **options) -> None:
        from paddleocr import PaddleOCR

        self.engine = PaddleOCR(device=device, lang="en", use_doc_orientation_classify=False,
                                use_doc_unwarping=False, use_textline_orientation=False, **options)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        self._device, self._rec = device, None

    def read(self, images: Sequence[np.ndarray]) -> list[list[TextLine]]:
        out = []
        for res in self.engine.predict(list(images)):
            out.append([TextLine(t, float(c), tuple((float(x), float(y)) for x, y in poly))
                        for t, c, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"])])
        return out

    def read_single(self, images: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        if self._rec is None:
            from paddleocr import TextRecognition

            self._rec = TextRecognition(model_name="PP-OCRv6_medium_rec", device=self._device)
        return [(r["rec_text"], float(r["rec_score"])) for r in self._rec.predict(list(images), batch_size=32)]
