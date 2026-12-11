"""Builds a small fake Roboflow COCO export with known answers, shaped like NPDS."""
from __future__ import annotations

import hashlib
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.dataprep.neardup import dihedral

SIZE = 640
LETTERS, STATES = "ABCDEFGHJKLMNPRSTUVWXYZ", ["MH", "GJ", "KA", "TN", "DL", "UP"]
# Which dihedral transform repairs a copy that was damaged with transform k.
INVERSE = {0: 0, 1: 3, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 7: 7}


def random_number(rng: random.Random) -> str:
    return (rng.choice(STATES) + f"{rng.randint(1, 49):02d}" + "".join(rng.choices(LETTERS, k=2))
            + f"{rng.randint(1, 9999):04d}")


def photo(rng: random.Random, number: str, two_line: bool) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """A busy background with one plate. Returns the image and the plate box."""
    npr = np.random.default_rng(rng.randrange(2**32))
    img = cv2.resize(npr.integers(30, 190, (7, 7, 3), dtype=np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    for _ in range(12):
        p, q = npr.integers(0, SIZE, 2), npr.integers(0, SIZE, 2)
        cv2.rectangle(img, tuple(map(int, p)), tuple(map(int, q)), tuple(map(int, npr.integers(20, 220, 3))), -1)
    w, h = (170, 110) if two_line else (270, 64)
    x, y = rng.randint(90, SIZE - w - 90), rng.randint(90, SIZE - h - 90)
    cv2.rectangle(img, (x, y), (x + w, y + h), (245, 245, 245), -1)
    cv2.rectangle(img, (x + 2, y + 2), (x + w - 2, y + h - 2), (10, 10, 10), 2)
    font = cv2.FONT_HERSHEY_DUPLEX
    if two_line:
        cv2.putText(img, number[:4], (x + 34, y + 46), font, 1.25, (10, 10, 10), 2, cv2.LINE_AA)
        cv2.putText(img, number[4:], (x + 14, y + 94), font, 1.2, (10, 10, 10), 2, cv2.LINE_AA)
    else:
        cv2.putText(img, number, (x + 14, y + 43), font, 1.15, (10, 10, 10), 2, cv2.LINE_AA)
    return img, (x, y, w, h)


def tilt(img: np.ndarray, box, degrees: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Rotate a little about the centre, leaving black corners, as the NPDS augmentation does."""
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), degrees, 1.0)
    x, y, w, h = box
    corners = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]], dtype=np.float64)
    q = corners @ m.T
    x0, y0 = np.clip(q.min(0), 0, SIZE - 1)
    x1, y1 = np.clip(q.max(0), 0, SIZE - 1)
    return cv2.warpAffine(img, m, (SIZE, SIZE)), (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def turn_box(box, k: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[y:y + h, x:x + w] = 1
    ys, xs = np.nonzero(dihedral(mask, k))
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def build(dest: Path, n_photos: int = 20, seed: int = 0, max_tilt: float = 0.0) -> dict[str, dict]:
    """Write the export as train/ and valid/ folders. Returns the truth per file name.

    Photo 1 is photo 0 saved under another name. Photos 2 to 5 are different photos of that same vehicle. The first image also carries boxes that need cleaning,
    and one image has no plate.
    """
    rng = random.Random(seed)
    truth: dict[str, dict] = {}
    coco = {s: {"images": [], "annotations": [], "categories": [
        {"id": 0, "name": "plates", "supercategory": "none"},
        {"id": 1, "name": "number-plate", "supercategory": "plates"}]} for s in ("train", "valid")}
    for s in coco:
        (dest / s).mkdir(parents=True)
    ann = 0
    first = None
    for n in range(n_photos):
        number, two_line = random_number(rng), rng.random() < 0.3
        if 2 <= n <= 5:
            number = first[2]
        img, box = photo(rng, number, two_line)
        if n == 0:
            first = (img, box, number)
        elif n == 1:
            img, box, number = first
        stem = f"car-{n}" if n != 1 else "renamed-download"
        for c in range(3):
            k = rng.randrange(8)
            copy, copy_box = tilt(img, box, rng.uniform(-max_tilt, max_tilt)) if max_tilt else (img, box)
            split = rng.choice(["train", "train", "train", "valid"])  # copies straddle the splits, as they might in NPDS
            out = np.clip(dihedral(copy, k).astype(np.int16) + rng.randint(-20, 20), 0, 255).astype(np.uint8)
            name = f"{stem}_jpg.rf.{hashlib.md5(f'{seed}{stem}{c}'.encode()).hexdigest()}.jpg"
            cv2.imwrite(str(dest / split / name), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
            d = coco[split]
            iid = len(d["images"])
            d["images"].append({"id": iid, "file_name": name, "width": SIZE, "height": SIZE})
            truth[name] = {"fix": INVERSE[k], "number": number, "two_line": two_line}
            if n == n_photos - 1 and c == 0:
                continue  # an image with no plate
            boxes = [turn_box(copy_box, k)]
            if n == 0 and c == 0:
                boxes += [boxes[0], (600, 600, 80, 80), (5, 5, 0.5, 30)]  # duplicate, out of bounds, degenerate
            for b in boxes:
                d["annotations"].append({"id": ann, "image_id": iid, "category_id": 1, "bbox": list(b),
                                         "area": b[2] * b[3], "iscrowd": 0})
                ann += 1
    for s, d in coco.items():
        (dest / s / "_annotations.coco.json").write_text(json.dumps(d))
    return truth


def write_sidecars(truth: dict[str, dict], processed: Path) -> None:
    """What read_plates.py and find_turned.py would write if they made no mistakes."""
    from src.dataprep.orientation import DEFECTS

    processed.mkdir(parents=True, exist_ok=True)
    with (processed / "plate_readings.csv").open("w") as r, (processed / "turn_scores.csv").open("w") as t:
        r.write("image,part,box,defect,decided_by,text,confidence,box_w,box_h\n")
        t.write("image,part,p0,p90,p180,p270\n")
        for name, v in truth.items():
            defect = DEFECTS[v["fix"]]
            r.write(f"{name},x,0,{defect},format,{v['number']},0.99,100,30\n")
            t.write(f"{name},x,{'0.99' if defect in ('upright', 'mirrored') else '0.01'},0,0,0\n")


def zip_dir(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w") as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src))
