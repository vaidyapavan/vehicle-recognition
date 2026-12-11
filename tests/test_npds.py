import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.dataprep import neardup, npds
from tests import fake_npds

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,key", [
    ("car1_jpg.rf.0a1b2c.jpg", "car1"),
    ("Car1_JPEG.rf.ff.jpg", "car1"),
    ("a.b-c_png.rf.9.jpg", "a.b-c"),
    ("gate_mp4-12_jpg.rf.aa.jpg", "gate_mp4"),
    ("gate_mp4-13_jpg.rf.bb.jpg", "gate_mp4"),
    ("plain.jpg", "plain"),
])
def test_group_key(name, key):
    assert npds.group_key(name) == key


def test_split_is_deterministic_and_near_ratio():
    sizes = {f"g{i}": 1 + i % 4 for i in range(1000)}
    a = npds.split_groups(sizes, seed=1)
    assert a == npds.split_groups(dict(reversed(sizes.items())), seed=1)
    assert a != npds.split_groups(sizes, seed=2)
    got = Counter()
    for g, s in a.items():
        got[s] += sizes[g]
    total = sum(sizes.values())
    for s, r in npds.RATIOS.items():
        assert abs(got[s] / total - r) < 0.01


def test_union_find_ignores_order():
    pairs = [("c", "b"), ("b", "a"), ("x", "y")]
    a, b = npds.UnionFind(), npds.UnionFind()
    for p in pairs:
        a.union(*p)
    for p in reversed(pairs):
        b.union(*reversed(p))
    assert [a.find(k) for k in "abcxy"] == [b.find(k) for k in "abcxy"] == ["a", "a", "a", "x", "x"]


def test_clean_boxes():
    boxes = [(10, 10, 50, 20), (10, 10, 50, 20), (90, 90, 30, 30), (5, 5, 0.5, 9), (-5, 0, 20, 10)]
    kept, ch = npds.clean_boxes(boxes, 100, 100)
    assert kept == [(10, 10, 50, 20), (90, 90, 10, 10), (0, 0, 15, 10)]
    assert ch == {"clipped": 2, "dropped_duplicate": 1, "dropped_degenerate": 1}


def test_yolo_lines():
    assert npds.yolo_lines([(10, 20, 40, 10)], 100, 50) == ["0 0.300000 0.500000 0.400000 0.200000"]


@pytest.mark.parametrize("member", ["../evil.py", "/abs.py", "a/../../evil.py"])
def test_extract_refuses_path_escape(tmp_path, member):
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("ok.txt", "ok")
        zf.writestr(member, "bad")
    with pytest.raises(ValueError, match="unsafe path"):
        npds.safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_extract_refuses_symlink(tmp_path):
    z = tmp_path / "x.zip"
    info = zipfile.ZipInfo("link")
    info.external_attr = 0o120777 << 16
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="link"):
        npds.safe_extract(z, tmp_path / "out")


def test_json_cannot_point_outside(tmp_path):
    raw = tmp_path / "raw"
    fake_npds.build(raw, 3)
    cv2.imwrite(str(tmp_path / "secret.jpg"), np.zeros((8, 8, 3), np.uint8))
    jf = raw / "train" / "_annotations.coco.json"
    jf.write_text(jf.read_text().replace('"file_name": "', '"file_name": "../../secret.jpg", "x": "', 1))
    inv = npds.load_export(raw)
    assert inv.missing == ["../../secret.jpg"]


def test_near_duplicates_see_through_flips(tmp_path):
    rng = __import__("random").Random(3)
    imgs = [fake_npds.photo(rng, "MH12AB1234", False)[0] for _ in range(6)]
    paths = []
    for i, im in enumerate(imgs + [neardup.dihedral(imgs[2], 5), np.full((640, 640, 3), 128, np.uint8),
                                   np.full((640, 640, 3), 130, np.uint8)]):
        paths.append(tmp_path / f"{i}.jpg")
        cv2.imwrite(str(paths[-1]), im)
    prints = [neardup.fingerprint(p) for p in paths]
    assert set(neardup.near_duplicates(prints)) == {(2, 6)}  # and the two flat grey images are not matched


def run(*args):
    return subprocess.run([sys.executable, "-I", str(ROOT / "scripts/prepare_npds.py"), *map(str, args)],
                          capture_output=True, text=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The whole pipeline: nested zip, extract, inspect, build."""
    t = tmp_path_factory.mktemp("npds")
    truth = fake_npds.build(t / "src", 60, seed=5)
    fake_npds.write_sidecars(truth, t / "processed")
    (t / "src/train" / "broken_jpg.rf.00.jpg").write_bytes(b"not a jpeg")
    jf = t / "src/train/_annotations.coco.json"
    jf.write_text(jf.read_text().replace('"images": [', '"images": [{"id": 99999, "file_name": "broken_jpg.rf.00.jpg", "width": 640, "height": 640}, ', 1))
    (t / "outer").mkdir()
    fake_npds.zip_dir(t / "src", t / "outer/export.zip")
    (t / "raw").mkdir()
    fake_npds.zip_dir(t / "outer", t / "raw/npds.zip")
    common = ["--raw", t / "raw", "--processed", t / "processed", "--workers", "4", "--max-group", "0.15"]
    results = [run(c, *common) for c in ("extract", "inspect", "build")]
    for r in results:
        assert r.returncode == 0, r.stdout + r.stderr
    return t, common, results, truth


def test_pipeline_is_clean(built):
    t, _, results, _ = built
    assert npds.verify_yolo(t / "processed/npds_yolo") == []
    assert "Unreadable images skipped: 1" in results[2].stdout
    assert (t / "processed/dataset_report/DATASET_REPORT.md").exists()


def test_only_the_right_images_are_used(built):
    t, _, _, truth = built
    rows = npds.read_manifest(t / "processed/npds_yolo")
    upright, flat = 0, (0, 4)  # dihedral index of upright, and of upright or mirrored
    for r in rows:
        assert truth[r["image"]]["fix"] in ((upright,) if r["split"] != "train" else flat)
    used = {r["image"] for r in rows}
    train_photos = {r["photo"] for r in rows if r["split"] == "train"}
    for name, v in truth.items():
        if npds.group_key(name) in train_photos:
            assert (name in used) == (v["fix"] in flat)  # training drops turned copies and nothing else
    for s in ("val", "test"):
        photos = [r["photo"] for r in rows if r["split"] == s]
        assert photos and len(photos) == len(set(photos))


def test_photos_of_one_vehicle_stay_together(built):
    t, _, _, truth = built
    where = {}
    for r in npds.read_manifest(t / "processed/npds_yolo"):
        where.setdefault(truth[r["image"]]["number"], set()).add((r["split"], r["group"]))
    assert len(where) > 20 and all(len(v) == 1 for v in where.values())


@pytest.mark.parametrize("name", ["plate_readings.csv", "turn_scores.csv"])
def test_build_refuses_half_finished_readings(built, tmp_path, name):
    t, _, _, _ = built
    import shutil
    for n in ("plate_readings.csv", "turn_scores.csv"):
        shutil.copy(t / "processed" / n, tmp_path / n)
    lines = (tmp_path / name).read_text().splitlines()
    (tmp_path / name).write_text("\n".join(lines[:-5]) + "\n")
    r = run("build", "--raw", t / "raw", "--processed", tmp_path, "--workers", "4")
    assert r.returncode == 1 and "STOP: 5 images are missing" in r.stdout
    assert not (tmp_path / "npds_yolo").exists()


def test_build_stops_on_an_oversized_group(built):
    _, common, _, _ = built
    r = run("build", *common, "--force", "--max-group", "0.05")
    assert r.returncode == 1 and "too loose" in r.stdout


def test_build_will_not_overwrite_without_force(built):
    _, common, _, _ = built
    assert run("build", *common).returncode != 0
    assert run("build", *common, "--force").returncode == 0


@pytest.mark.parametrize("column,what", [("photo", "photo"), ("group", "vehicle group")])
def test_verify_catches_a_leak(built, tmp_path, column, what):
    import csv
    import shutil
    t, _, _, _ = built
    out = tmp_path / "copy"
    shutil.copytree(t / "processed/npds_yolo", out)
    rows = npds.read_manifest(out)
    count = Counter(r[column] for r in rows)
    moved = next(r for r in rows if r["split"] == "train" and count[r[column]] > 1)
    moved["split"] = "test"
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, npds.MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert any(p.startswith(f"LEAK: {what}") for p in npds.verify_yolo(out))


@pytest.mark.parametrize("column,value,problem", [("orientation", "mirrored", "mirrored images"), ("photo", "same", "more than one copy")])
def test_verify_catches_a_bad_test_split(built, tmp_path, column, value, problem):
    import csv
    import shutil
    t, _, _, _ = built
    out = tmp_path / "copy"
    shutil.copytree(t / "processed/npds_yolo", out)
    rows = npds.read_manifest(out)
    for r in rows:
        if r["split"] == "test":
            r[column] = value
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, npds.MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert any(problem in p for p in npds.verify_yolo(out))


def test_train_only_groups_stay_in_train():
    sizes = {f"g{i}": 1 for i in range(100)}
    forced = [f"g{i}" for i in range(30)]
    out = npds.split_groups(sizes, seed=1, train_only=forced)
    assert {out[g] for g in forced} == {"train"}
    assert Counter(out.values()) == {"train": 80, "val": 10, "test": 10}


def test_labels_land_on_the_plate(built):
    """The plate is the brightest thing in the fake photos, so a label on it must be mostly white."""
    t, _, _, _ = built
    out = t / "processed/npds_yolo"
    checked = 0
    for lf in (out / "labels/train").iterdir():
        lines = lf.read_text().splitlines()
        if len(lines) != 1:
            continue
        img = cv2.imread(str(out / "images/train" / f"{lf.stem}.jpg"), cv2.IMREAD_GRAYSCALE)
        _, cx, cy, w, h = (float(v) * 640 for v in lines[0].split())
        patch = img[int(cy - h / 2):int(cy + h / 2), int(cx - w / 2):int(cx + w / 2)]
        assert (patch > 190).mean() > 0.5
        checked += 1
    assert checked > 20
