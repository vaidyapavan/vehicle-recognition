"""Score vehicle comparison on the test vehicles. Run in `vrs`. Takes about 15 minutes.

    python -I scripts/eval_matcher.py

Writes data/processed/vehicles/score.json and example pictures next to it. Nothing is tuned here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from train_matcher import pairs, photos  # noqa: E402

from src.matching import evaluate as ev  # noqa: E402
from src.matching.compare import VehicleMatcher  # noqa: E402
from src.matching.conditions import CONDITIONS  # noqa: E402
from src.matching.crops import crops  # noqa: E402
from src.matching.decide import DIFFERENT, REVIEW, SAME, PlateReading, decide  # noqa: E402
from src.matching.embed import MODELS, Embedder  # noqa: E402

OUT = ROOT / "data/processed/vehicles"


def load(r: dict) -> np.ndarray:
    return cv2.imread(str(ROOT / "data/processed/npds_yolo/images" / r["split"] / r["image"]))


def share(xs) -> float:
    return round(float(np.mean(xs)), 4) if len(xs) else float("nan")


def by_vehicle(rows, a, x, n=1000) -> list[float]:
    """95% interval for a share of same-vehicle pairs, resampling vehicles."""
    nums = np.array([rows[i]["number"] for i in a])
    groups = [x[nums == k] for k in sorted(set(nums))]
    rng = np.random.default_rng(0)
    got = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return [round(float(v), 4) for v in np.percentile(got, [2.5, 97.5])]


def main() -> int:
    rows = photos("test")
    a, b, same, kind = pairs(rows)
    report: dict = {"vehicles": len({r["number"] for r in rows}), "photos": len(rows),
                    "same_pairs": {k: int((same & (kind == k)).sum()) for k in sorted(set(kind))},
                    "different_pairs": int((~same).sum())}
    images = [load(r) for r in rows]

    # 1. Models as they come, on looks alone, with the number hidden
    cut = [crops(im, r["vehicle"], r["plate"]) for im, r in zip(images, rows)]
    report["models"] = {}
    for name in MODELS:
        try:
            e = Embedder(name)
        except Exception as problem:  # noqa: BLE001 - a comparison model that is not downloaded is left out
            print(f"{name} left out: {problem}")
            continue
        whole, front = (e([c[k] for c in cut]) for k in ("whole", "front"))
        for label, s in (("whole", (whole[a] * whole[b]).sum(1)), ("whole+front", ((whole[a] * whole[b]).sum(1) + (front[a] * front[b]).sum(1)) / 2)):
            report["models"][f"{name} {label}"] = {"auc": round(ev.auc(s[same], s[~same]), 4), "eer": round(ev.eer(s[same], s[~same]), 4),
                                                   "accepted_at_1pct": round(ev.accept_rate(s[same], s[~same], .01), 4)}
        del e

    # 2. The system itself
    with VehicleMatcher.from_config() as m:
        at = m.thresholds
        seen = {"same light": [m.look(im) for im in images]}
        second = sorted(set(b[same]) | set(a[same]))
        for c in CONDITIONS:
            if c != "same light":
                got = {i: m.look(CONDITIONS[c](images[i], tuple(rows[i]["vehicle"]))) for i in second}
                seen[c] = [got.get(i) for i in range(len(rows))]
        prob = m.calibration.probability

    def visual(x, y):
        return float(prob(float(x.vector @ y.vector))) if x.vector is not None and y.vector is not None else None

    def score(c: str, want=None) -> dict:
        """Look-only scores, then decisions with and without the numbers."""
        rng = np.random.default_rng(0)
        pos = np.where(same & (want if want is not None else True))[0]
        neg = np.where(~same & (want if want is not None else True))[0]
        if c != "same light":
            neg = np.array([k for k in neg if seen[c][b[k]] is not None])
        neg = rng.choice(neg, min(20000, len(neg)), replace=False)
        out, made = {"same_pairs": len(pos), "different_pairs": len(neg)}, {}
        for what, idx in (("same", pos), ("different", neg)):
            made[what] = [(seen["same light"][a[k]], seen[c][b[k]]) for k in idx]
        v = {w: np.array([np.nan if (p := visual(x, y)) is None else p for x, y in made[w]]) for w in made}
        p, n = (v[w][~np.isnan(v[w])] for w in ("same", "different"))
        out["looks"] = {"auc": round(ev.auc(p, n), 4), "eer": round(ev.eer(p, n), 4), "accepted_at_1pct": round(ev.accept_rate(p, n, .01), 4)}
        for mode in ("with_number", "number_unreadable"):
            res = {w: [decide(x.reading if mode == "with_number" else PlateReading(), y.reading if mode == "with_number" else PlateReading(),
                              visual(x, y), at).decision for x, y in made[w]] for w in made}
            d = {w: {k: share([r == k for r in res[w]]) for k in (SAME, DIFFERENT, REVIEW)} for w in res}
            sure = [(r, w) for w in res for r in res[w] if r != REVIEW]
            right = {w: share([r == (SAME if w == "same" else DIFFERENT) for r in res[w] if r != REVIEW]) for w in res}
            out[mode] = {**d, "false_accept": d["different"][SAME], "false_reject": d["same"][DIFFERENT],
                         "balanced_accuracy_when_decided": round((right["same"] + right["different"]) / 2, 4), "decided": len(sure)}
            if c == "same light" and want is None:
                out[mode]["same_95"] = by_vehicle(rows, a[pos], np.array([r == SAME for r in res["same"]]))
        return out

    report["thresholds"] = {"same_at": at.same_at, "different_at": at.different_at}
    report["by_condition"] = {c: score(c) for c in CONDITIONS}
    report["by_type"] = {k: score("same light", kind == k) for k in ("car", "bus")}
    unseen = np.array([rows[i]["split"] == "test" and rows[j]["split"] == "test" for i, j in zip(a, b)])
    report["photos_never_seen_by_the_plate_detector"] = score("same light", unseen)

    # 3. Look-alikes: for every photo, the most similar photo of another vehicle
    vec = np.stack([p.vector if p.vector is not None else np.zeros(m.calibration.project.shape[1]) for p in seen["same light"]])
    sim = vec @ vec.T
    num, view, kd = (np.array([r[k] for r in rows]) for k in ("number", "view", "kind"))
    sim[(num[:, None] == num[None]) | (view[:, None] != view[None]) | (kd[:, None] != kd[None])] = -2
    twin = sim.argmax(1)
    twins = [(seen["same light"][i], seen["same light"][j]) for i, j in enumerate(twin) if sim[i, j] > -2]
    report["look_alikes"] = {}
    for mode in ("with_number", "number_unreadable"):
        res = [decide(x.reading if mode == "with_number" else PlateReading(), y.reading if mode == "with_number" else PlateReading(),
                      visual(x, y), at).decision for x, y in twins]
        report["look_alikes"][mode] = {"pairs": len(res), **{k: share([r == k for r in res]) for k in (SAME, DIFFERENT, REVIEW)}}
    (OUT / "score.json").write_text(json.dumps(report, indent=2))

    # 4. Pictures
    v = np.array([np.nan if (p := visual(seen["same light"][i], seen["same light"][j])) is None else p for i, j in zip(a, b)])
    pick = {"right_same": np.where(same & (v >= at.same_at))[0][:4], "missed_same": sorted(np.where(same & (v <= at.different_at))[0], key=lambda k: v[k])[:4],
            "right_different": np.where(~same & (v <= at.different_at))[0][:4], "wrong_same": sorted(np.where(~same & (v >= at.same_at))[0], key=lambda k: -v[k])[:4]}
    for name, ks in pick.items():
        tiles = []
        for k in ks:
            t = [cv2.resize(images[i], (300, 300)) for i in (a[k], b[k])]
            pair = np.hstack(t)
            cv2.putText(pair, f"{rows[a[k]]['number']} / {rows[b[k]]['number']}  looks {v[k]:.2f}", (6, 20), 0, .55, (0, 0, 255), 2, cv2.LINE_AA)
            tiles.append(pair)
        if tiles:
            cv2.imwrite(str(OUT / f"examples_{name}.jpg"), np.vstack(tiles))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
