"""Check that the `vrs-ocr` environment sees the GPU and can read a plate with PaddleOCR.

Usage: python scripts/check_env_ocr.py
"""
from __future__ import annotations

import re
import sys

import cv2
import numpy as np
import paddle

EXPECTED = "MH12AB1234"


def make_plate() -> np.ndarray:
    """Draw a clean synthetic plate, so the check needs no data."""
    img = np.full((120, 520, 3), 255, np.uint8)
    cv2.rectangle(img, (4, 4), (515, 115), (0, 0, 0), 3)
    cv2.putText(img, "MH 12 AB 1234", (30, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (0, 0, 0), 5, cv2.LINE_AA)
    return img


def main() -> int:
    print(f"python {sys.version.split()[0]} | paddle {paddle.__version__}")
    if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
        print("FAIL: paddle cannot see a CUDA device")
        return 1
    paddle.device.set_device("gpu:0")
    print(f"device {paddle.device.cuda.get_device_name(0)} | CUDA build {paddle.version.cuda()} | "
          f"cuDNN {paddle.version.cudnn()}")

    a = paddle.randn([2048, 2048])
    if not bool(paddle.isfinite(a @ a.T).all()):
        print("FAIL: matmul gave non-finite values")
        return 1

    import paddleocr
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        device="gpu:0",
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    result = ocr.predict(make_plate())[0]
    texts, scores = result["rec_texts"], result["rec_scores"]
    joined = re.sub(r"[^A-Z0-9]", "", "".join(texts).upper())
    print(f"paddleocr {paddleocr.__version__} | raw {texts} | scores {[round(float(s), 3) for s in scores]} | "
          f"normalised {joined}")
    print(f"peak VRAM {paddle.device.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    if joined != EXPECTED:
        print(f"FAIL: expected {EXPECTED}")
        return 1
    print("PASS: vrs-ocr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
