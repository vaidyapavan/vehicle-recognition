"""Turn pictures into vectors, so that similar vehicles get similar vectors."""
from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.matching.crops import square

ROOT = Path(__file__).resolve().parents[2]
PRETRAINED = ROOT / "models/pretrained"
MODELS = ("dinov2", "clip")


class Embedder:
    """Picture to a unit vector. The similarity of two pictures is the dot product of their vectors."""

    def __init__(self, name: str = "dinov2", size: int | None = None, device: str = "cuda", batch: int = 32) -> None:
        import timm
        import torch

        self._torch, self.name, self._device, self._batch = torch, name, device, batch
        self._lock = threading.Lock()
        if name not in MODELS:
            raise ValueError(f"unknown model {name}")
        # Weights come from local files, so that nothing is fetched while the system runs.
        make, weights = {"dinov2": ("vit_base_patch14_dinov2.lvd142m", "dinov2/model.safetensors"),
                         "clip": ("vit_base_patch16_clip_224.openai", "clip/open_clip_model.safetensors")}[name]
        self.size = size or 224
        net = timm.create_model(make, pretrained=True, img_size=self.size, **({"num_classes": 0} if name == "dinov2" else {}),
                                pretrained_cfg_overlay={"file": str(PRETRAINED / weights)})
        self._mean, self._std = (np.array(net.pretrained_cfg[k], np.float32).reshape(3, 1, 1) for k in ("mean", "std"))
        self._net = net.eval().to(device)

    def __call__(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """BGR pictures of any size. Returns one row each."""
        torch, out = self._torch, []
        for i in range(0, len(images), self._batch):
            x = np.stack([square(im, self.size)[..., ::-1] for im in images[i:i + self._batch]]).transpose(0, 3, 1, 2)
            x = (x.astype(np.float32) / 255 - self._mean) / self._std
            with self._lock, torch.inference_mode(), torch.autocast("cuda", torch.float16, enabled=self._device == "cuda"):
                y = self._net(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self._device)).float()
                out.append(torch.nn.functional.normalize(y, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


class Joined:
    """Several models used together: their vectors side by side."""

    def __init__(self, models: Sequence[Embedder]) -> None:
        self.models = list(models)

    def __call__(self, images: Sequence[np.ndarray]) -> np.ndarray:
        return np.concatenate([m(images) for m in self.models], 1)


def load(name: str) -> Embedder | Joined:
    """One model, such as "dinov2", or several, such as "dinov2+clip"."""
    names = name.split("+")
    return Embedder(name) if len(names) == 1 else Joined([Embedder(n) for n in names])
