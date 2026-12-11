"""Charts and sample grids for the dataset report."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"


def columns(values: list[float], edges: list[float], labels: list[str], title: str, xlabel: str, out: Path) -> None:
    """One-series column chart of a histogram with hand-picked bins."""
    counts, _ = np.histogram(values, bins=edges)
    share = counts / max(1, counts.sum()) * 100
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
    ax.bar(range(len(counts)), share, width=0.5, color=BLUE, zorder=2)
    top = int(share.argmax())
    ax.annotate(f"{share[top]:.0f}%", (top, share[top]), xytext=(0, 4), textcoords="offset points",
                ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(counts)), labels, color=MUTED, fontsize=9)
    ax.tick_params(axis="y", colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylim(0, max(share.max() * 1.15, 1))
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def montage(tiles: list[tuple[np.ndarray, str]], out: Path, cols: int = 5, size: int = 220) -> None:
    """Grid of labelled images on white."""
    cap = 24
    rows = -(-len(tiles) // cols)
    sheet = np.full((max(1, rows) * (size + cap), cols * size, 3), 255, np.uint8)
    for n, (img, label) in enumerate(tiles):
        y, x = (n // cols) * (size + cap), (n % cols) * size
        scale = min((size - 6) / img.shape[1], (size - 6) / img.shape[0])
        fit = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        oy, ox = y + (size - fit.shape[0]) // 2, x + (size - fit.shape[1]) // 2
        sheet[oy:oy + fit.shape[0], ox:ox + fit.shape[1]] = fit
        cv2.putText(sheet, label[:30], (x + 6, y + size + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (25, 25, 25), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)


def sample_grid(images_dir: Path, labels_dir: Path, out: Path, n: int = 20, seed: int = 0) -> None:
    """Random images from one split with their plate boxes drawn."""
    files = sorted(images_dir.iterdir())
    tiles = []
    for p in random.Random(seed).sample(files, min(n, len(files))):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        for ln in (labels_dir / f"{p.stem}.txt").read_text().splitlines():
            _, cx, cy, bw, bh = map(float, ln.split())
            a = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
            b = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            cv2.rectangle(img, a, b, (0, 0, 255), 3)
        tiles.append((img, p.stem))
    montage(tiles, out)


def write_report(yolo: Path, rows: list[dict[str, str]], out: Path, notes: list[str]) -> Path:
    """Write DATASET_REPORT.md with charts. `rows` is the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    widths, boxes_per = [], []
    table = []
    for split in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split]
        n = [int(r["boxes"]) for r in sub]
        boxes_per += n
        for r in sub:
            for ln in (yolo / "labels" / split / f"{Path(r['image']).stem}.txt").read_text().splitlines():
                # Size after the 640-pixel resize used in training.
                widths.append(float(ln.split()[3]) * 640)
        table.append((split, len(sub), len({r["photo"] for r in sub}), len({r["group"] for r in sub}), sum(n), sum(v == 0 for v in n)))
        sample_grid(yolo / "images" / split, yolo / "labels" / split, out / f"samples_{split}.jpg")
    columns(boxes_per, [0, 1, 2, 3, 4, 10**6], ["0", "1", "2", "3", "4+"], "Plates per image", "Plates in the image",
            out / "boxes_per_image.png")
    columns(widths, [0, 32, 64, 128, 256, 384, 10**6], ["<32", "32-63", "64-127", "128-255", "256-383", "384+"],
            "Plate width in a 640-pixel image", "Width (pixels)", out / "plate_width.png")

    total = sum(t[1] for t in table)
    photos = sum(t[2] for t in table)
    q = np.percentile(widths, [5, 50, 95]) if widths else [0, 0, 0]
    lines = [
        "# NPDS dataset report", "",
        "Source: Indian Number Plate Dataset (NPDS), Mendeley Data, DOI 10.17632/sxrnr7hwtk.1, CC BY 4.0.", "",
        "## Splits", "",
        "| Split | Images | Photos | Share of photos | Vehicles | Plates | Images with no plate |", "|---|---|---|---|---|---|---|",
        *[f"| {s} | {i:,} | {p:,} | {p / max(1, photos):.1%} | {g:,} | {b:,} | {e:,} |" for s, i, p, g, b, e in table],
        "| **Total** | " + " | ".join([f"{sum(t[1] for t in table):,}", f"{photos:,}", "",
                                       *(f"{sum(t[c] for t in table):,}" for c in (3, 4, 5))]) + " |", "",
        "All photos of one vehicle stay in one split, as far as the plate could be read. Training uses several altered "
        "copies of each photo. Validation and test use one.", "",
        "## Plates", "", f"Plate width in a 640-pixel image: median {q[1]:.0f} px, 5th percentile {q[0]:.0f} px, "
        f"95th percentile {q[2]:.0f} px.", "", "![Plates per image](boxes_per_image.png)", "",
        "![Plate width](plate_width.png)", "", "## Checks and cleaning", "", *[f"- {n}" for n in notes], "",
        "## Samples", "", *[f"![{s} samples](samples_{s}.jpg)" for s in ("train", "val", "test")], "",
    ]
    path = out / "DATASET_REPORT.md"
    path.write_text("\n".join(lines))
    return path
