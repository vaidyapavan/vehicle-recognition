"""Check that the `vrs` environment sees the GPU and can run YOLO on it.

Usage: python scripts/check_env_vrs.py
"""
from __future__ import annotations

import sys
import time

import torch
import torchvision
import ultralytics


def main() -> int:
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | "
          f"torchvision {torchvision.__version__} | ultralytics {ultralytics.__version__}")
    if not torch.cuda.is_available():
        print("FAIL: torch cannot see a CUDA device")
        return 1

    print(f"device {torch.cuda.get_device_name(0)} | CUDA build {torch.version.cuda} | "
          f"cuDNN {torch.backends.cudnn.version()}")

    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    if not torch.isfinite(a @ a.T).all():
        print("FAIL: FP16 matmul gave non-finite values")
        return 1

    # Architecture only (random weights): proves the conv path works without downloading anything.
    model = ultralytics.YOLO("yolo11n.yaml").model.cuda().eval().half()
    x = torch.rand(1, 3, 640, 640, device="cuda").half()
    with torch.inference_mode():
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
    print(f"YOLO11n FP16 forward: {(time.perf_counter() - start) / 20 * 1000:.1f} ms | "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print("PASS: vrs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
