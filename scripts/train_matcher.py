"""Calibrate vehicle comparison on the development vehicles and choose its thresholds. Run in `vrs`.

    python -I scripts/train_matcher.py

Needs data/processed/vehicles/index.json. Never looks at the test vehicles. Writes models/matcher/calibration.npz and
model.json. Thresholds come from vehicles left out of the fit (5 folds), so that they are not flattering.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.matching import evaluate as ev  # noqa: E402
from src.matching.calibrate import Calibration, fit, fit_probability  # noqa: E402
from src.matching.conditions import CONDITIONS  # noqa: E402
from src.matching.crops import crops  # noqa: E402
from src.matching.embed import load  # noqa: E402

DATA, OUT = ROOT / "data/processed/vehicles", ROOT / "models/matcher"
MODEL = "dinov2+clip"       # together they accept 67% of the development pairs at 1% false accepts; DINOv2 alone 59%, CLIP alone 53%
MAX_FAR, MAX_FRR = 0.01, 0.02       # SAME may be wrong this often, and DIFFERENT this often, when only appearance decides


def photos(part: str) -> list[dict]:
    rows = json.loads((DATA / "index.json").read_text())
    thumbs = np.load(DATA / "thumbs.npy")
    return [{**r, "thumb": t} for r, t in zip(rows, thumbs) if r["part"] == part]


def embed(model, rows: list[dict], conditions=tuple(CONDITIONS)) -> dict[str, np.ndarray]:
    """One array per condition: the vectors of the whole vehicle and its front, side by side."""
    out = {}
    for name in conditions:
        got = []
        for r in rows:
            img = cv2.imread(str(ROOT / "data/processed/npds_yolo/images" / r["split"] / r["image"]))
            got.append(crops(CONDITIONS[name](img, r["vehicle"]), r["vehicle"], r["plate"]))
        out[name] = np.concatenate([model([g[k] for g in got]) for k in ("whole", "front")], 1)
    return out


def pairs(rows: list[dict]):
    """Every two photos from the same side: indices, whether it is the same vehicle, whether the same type.

    Copies of one photo are left out of the same-vehicle pairs."""
    a, b = np.triu_indices(len(rows), 1)
    num, view, kind = (np.array([r[k] for r in rows]) for k in ("number", "view", "kind"))
    thumb = np.stack([r["thumb"] for r in rows])
    same, side, type_ = num[a] == num[b], view[a] == view[b], kind[a] == kind[b]
    copy = same & ((thumb[a] * thumb[b]).sum(1) > 0.93)
    keep = side & ~copy & (same | type_)        # a truck against a motorcycle is too easy to count
    return a[keep], b[keep], same[keep], kind[a][keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=128)
    ap.add_argument("--shrink", type=float, default=1.0)
    args = ap.parse_args()
    rows = photos("dev")
    raw = embed(load(MODEL), rows)
    plain = raw["same light"]
    names = [f"{r['number']} {r['view']}" for r in rows]
    a, b, same, kind = pairs(rows)
    groups = sorted({r["group"] for r in rows})
    fold_of = {g: i % 5 for i, g in enumerate(np.random.default_rng(0).permutation(groups))}
    fold = np.array([fold_of[r["group"]] for r in rows])

    def train(idx, with_conditions: bool) -> Calibration:
        used = list(CONDITIONS) if with_conditions else ["same light"]
        return fit(np.concatenate([raw[c][idx] for c in used]), [names[i] for i in idx] * len(used), args.keep, args.shrink)

    def left_out(with_conditions: bool, second: str) -> tuple[np.ndarray, np.ndarray]:
        """Scores of pairs whose vehicles were not in the fit. The second photo is seen under a condition."""
        sims, which = [], []
        for k in range(5):
            cal = models[with_conditions][k]
            x, y = cal.vectors(plain), cal.vectors(raw[second])
            q = (fold[a] == k) & (fold[b] == k)
            sims.append((x[a[q]] * y[b[q]]).sum(1))
            which.append(np.where(q)[0])
        return np.concatenate(sims), np.concatenate(which)

    models = {w: [train(np.where(fold != k)[0], w) for k in range(5)] for w in (False, True)}

    print("development vehicles left out of the fit: same-vehicle pairs accepted at 1% false accepts / area under ROC")
    print(f"{'':16}{'not calibrated':>18}{'calibrated':>18}{'with conditions':>18}")
    for c in CONDITIONS:
        line = f"{c:16}"
        s = (plain[a] * raw[c][b]).sum(1) / 2
        line += f"{ev.accept_rate(s[same], s[~same], .01):10.3f} {ev.auc(s[same], s[~same]):.3f}"
        for w in (False, True):
            s, q = left_out(w, c)
            line += f"{ev.accept_rate(s[same[q]], s[~same[q]], .01):12.3f} {ev.auc(s[same[q]], s[~same[q]]):.3f}"
        print(line)

    s, q = left_out(True, "same light")
    print("by type:", {k: (round(ev.accept_rate(s[same[q] & (kind[q] == k)], s[~same[q] & (kind[q] == k)], .01), 3),
                           int((same[q] & (kind[q] == k)).sum())) for k in ("car", "bus")})
    pos, neg = s[same[q]], s[~same[q]]
    cal = train(np.arange(len(rows)), True)
    cal.model = MODEL
    cal.slope, cal.offset = fit_probability(pos, neg)
    prob = cal.probability
    high, low = float(prob(np.quantile(neg, 1 - MAX_FAR))), float(prob(np.quantile(pos, MAX_FRR)))
    OUT.mkdir(parents=True, exist_ok=True)
    cal.save(OUT / "calibration.npz")
    info = {"name": "dinov2_clip_lda", "version": 2, "embedding": "DINOv2 ViT-B/14 (Apache 2.0) and CLIP ViT-B/16 (MIT), whole vehicle and front",
            "same_at": round(high, 4), "different_at": round(low, 4),
            "chosen_on": f"{len(set(r['number'] for r in rows))} development vehicles, {int(same[q].sum())} same-vehicle pairs, 5 folds",
            "max_false_accept": MAX_FAR, "max_false_reject": MAX_FRR}
    (OUT / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
