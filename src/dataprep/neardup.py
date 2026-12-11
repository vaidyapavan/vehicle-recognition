"""Find the same photo saved under different names, even if one copy is flipped or rotated.

Filename grouping cannot see these, and they would leak test images into training. Each pair must pass
two tests: a close perceptual hash, then a high correlation between small thumbnails.
"""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

THUMB = 32
MAX_HAMMING = 8       # of 64 bits
MIN_CORRELATION = 0.95
MIN_CONTRAST = 8.0    # grey-level std. Flat images all look alike, so they are never matched


def dihedral(img: np.ndarray, k: int) -> np.ndarray:
    """One of the 8 flips and quarter turns. k = 0 is unchanged; 4 to 7 mirror first."""
    if k >= 4:
        img = np.fliplr(img)
    return np.ascontiguousarray(np.rot90(img, k % 4))


def _dhash(square: np.ndarray) -> np.uint64:
    small = cv2.resize(square, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


@dataclass
class Fingerprint:
    ok: bool
    width: int = 0
    height: int = 0
    contrast: float = 0.0
    hashes: np.ndarray | None = None   # (8,) uint64, one per dihedral transform
    thumb: np.ndarray | None = None    # (THUMB, THUMB) uint8


def fingerprint(path: Path) -> Fingerprint:
    """Decode fully, which also catches corrupt files."""
    cv2.setNumThreads(1)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return Fingerprint(ok=False)
    h, w = img.shape
    square = cv2.resize(img, (72, 72), interpolation=cv2.INTER_AREA)
    return Fingerprint(
        ok=True, width=w, height=h, contrast=float(square.std()),
        hashes=np.array([_dhash(dihedral(square, k)) for k in range(8)], dtype=np.uint64),
        thumb=cv2.resize(square, (THUMB, THUMB), interpolation=cv2.INTER_AREA),
    )


def fingerprint_all(paths: list[Path], workers: int = 16) -> list[Fingerprint]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fingerprint, paths, chunksize=64))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float32).ravel()
    y = b.astype(np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    d = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y) / d if d else 0.0


def near_duplicates(prints: list[Fingerprint], chunk: int = 512) -> Iterator[tuple[int, int]]:
    """Yield index pairs (i < j) that look like the same photo."""
    idx = np.array([i for i, p in enumerate(prints) if p.ok and p.contrast >= MIN_CONTRAST], dtype=np.int64)
    if idx.size < 2:
        return
    hashes = np.stack([prints[i].hashes for i in idx])
    seen: set[tuple[int, int]] = set()
    for start in range(0, idx.size, chunk):
        block = hashes[start:start + chunk, 0]
        for k in range(8):
            dist = np.bitwise_count(block[:, None] ^ hashes[None, :, k])
            for a, b in zip(*np.nonzero(dist <= MAX_HAMMING)):
                i, j = int(idx[start + a]), int(idx[b])
                if i >= j or (i, j) in seen:
                    continue
                if _correlation(prints[i].thumb, dihedral(prints[j].thumb, k)) >= MIN_CORRELATION:
                    seen.add((i, j))
                    yield i, j
