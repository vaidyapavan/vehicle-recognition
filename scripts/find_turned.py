"""Find images that are sideways or upside down. Run in `vrs`.

    python -I scripts/find_turned.py

The published valid and test images are almost all the right way up, so turning them ourselves gives labelled examples
for free. A small classifier learns from those and scores every image. Two models are trained, each on half of the
photos, and an image is always scored by a model that has never seen its photo.

Writes data/processed/turn_scores.csv: the probability that each image is turned by 0, 90, 180 and 270 degrees.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.models import ResNet18_Weights, resnet18  # noqa: E402

from src.dataprep import npds  # noqa: E402

SIZE = 224


def load(paths: list[Path]) -> torch.Tensor:
    def one(p: Path) -> np.ndarray:
        return cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(16) as ex:
        return torch.from_numpy(np.stack(list(ex.map(one, paths))))


def fold_of(key: str) -> int:
    return zlib.crc32(key.encode()) % 2


def turn(x: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for k in range(1, 4):
        m = label == k
        if m.any():
            out[m] = torch.rot90(x[m], k, (2, 3))
    return out


def augment(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy what was done to the train images: mirror, quarter turn, tilt, shear and salt-and-pepper noise."""
    n, dev = x.shape[0], x.device
    mirror = torch.rand(n, device=dev) < 0.5
    x = torch.where(mirror[:, None, None, None], x.flip(3), x)
    label = torch.randint(0, 4, (n,), device=dev)
    x = turn(x, label)
    r = (torch.rand(n, device=dev) * 2 - 1) * math.radians(15)
    sx, sy = ((torch.rand(2, n, device=dev) * 2 - 1) * math.radians(10)).tan()
    cos, sin, zero = r.cos(), r.sin(), torch.zeros(n, device=dev)
    theta = torch.stack([torch.stack([cos - sin * sy, cos * sx - sin, zero], 1),
                         torch.stack([sin + cos * sy, sin * sx + cos, zero], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    gain, bias = 0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=dev), (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.2
    x = (x * gain + bias).clamp(0, 1)
    noisy = torch.rand(n, 1, 1, 1, device=dev) < 0.7
    u = torch.rand_like(x)
    x = torch.where(noisy & (u < 0.0065), torch.zeros_like(x), torch.where(noisy & (u > 0.9935), torch.ones_like(x), x))
    return x, label


def normalise(x: torch.Tensor) -> torch.Tensor:
    return ((x - 0.45) / 0.225).expand(-1, 3, -1, -1)


def train(x: torch.Tensor, steps: int, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Linear(net.fc.in_features, 4)
    net = net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps)
    for step in range(steps):
        idx = torch.randint(0, x.shape[0], (64,))
        xb, y = augment(x[idx].cuda().float().unsqueeze(1) / 255)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(net(normalise(xb)).float(), y, label_smoothing=0.05)
        opt.zero_grad()
        scaler_loss(loss, opt)
        sched.step()
        if (step + 1) % 200 == 0:
            print(f"  step {step + 1}/{steps} loss {loss.item():.3f}", flush=True)
    return net.eval()


_scaler: torch.amp.GradScaler | None = None


def scaler_loss(loss: torch.Tensor, opt: torch.optim.Optimizer) -> None:
    global _scaler
    _scaler = _scaler or torch.amp.GradScaler("cuda")
    _scaler.scale(loss).backward()
    _scaler.step(opt)
    _scaler.update()


@torch.inference_mode()
def score(net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Probabilities for turns of 0, 90, 180, 270. Averages over the 4 turns and the mirror image."""
    out = []
    for i in range(0, x.shape[0], 256):
        xb = x[i:i + 256].cuda().float().unsqueeze(1) / 255
        total = 0
        for flip in (False, True):
            for k in range(4):
                v = torch.rot90(xb, k, (2, 3))
                if flip:
                    v = v.flip(3)
                with torch.autocast("cuda", dtype=torch.float16):
                    p = net(normalise(v)).float().softmax(1)
                if flip:
                    p = p[:, [0, 3, 2, 1]]  # mirroring swaps a left turn with a right turn
                total = total + p.roll(-k, 1)  # column j + k of the turned view is turn j of the image
        out.append((total / 8).cpu())
    return torch.cat(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/npds")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/turn_scores.csv")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--gpu-gb", type=float, default=8)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))

    recs = sorted(npds.load_export(a.raw).records, key=lambda r: r.path)
    x = load([r.path for r in recs])
    part = np.array([r.path.parent.name for r in recs])
    fold = np.array([fold_of(r.key) for r in recs])
    known = part != "train"
    print(f"{len(recs):,} images, {known.sum():,} used as right-way-up examples", flush=True)
    probs = torch.zeros(len(recs), 4)
    for f in (0, 1):
        print(f"model {f + 1} of 2", flush=True)
        net = train(x[torch.from_numpy(known & (fold != f))], a.steps, seed=f)
        sel = torch.from_numpy(fold == f)
        # Accuracy on photos this model has not seen, turned by us.
        torch.manual_seed(100 + f)
        hold = x[torch.from_numpy(known & (fold == f))]
        xb, y = augment(hold.cuda().float().unsqueeze(1) / 255)
        p = score(net, (xb.squeeze(1) * 255).byte().cpu())
        print(f"  accuracy on {len(hold):,} unseen photos: {(p.argmax(1) == y.cpu()).float().mean():.2%}", flush=True)
        probs[sel] = score(net, x[sel])
    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "part", "p0", "p90", "p180", "p270"])
        for r, p in zip(recs, probs.tolist()):
            w.writerow([r.path.name, r.path.parent.name, *(f"{v:.4f}" for v in p)])
    for s in ("train", "valid", "test"):
        sel = part == s
        print(f"{s}: {(probs[torch.from_numpy(sel)].argmax(1) == 0).float().mean():.1%} the right way up")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
