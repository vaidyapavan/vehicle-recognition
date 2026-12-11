from pathlib import Path

import pytest

from src.dataprep.npds import Record, UnionFind
from src.dataprep.selection import Evidence, Plate, edit_distance_at_most, link_vehicles, pick_eval_copy


def plate(defect="upright", text="MH12AB1234", by="format", conf=0.99):
    return Plate(defect, by, text, conf)


@pytest.mark.parametrize("p,plates,expected", [
    (0.95, [], True),
    (0.95, [plate("upside down")], True),          # a steep plate in a normal photo
    (0.60, [], False),
    (0.60, [plate("mirrored")], True),
    (0.60, [plate("upside down")], False),
    (0.60, [plate(), plate("upside down")], False),
    (0.10, [plate()], False),
])
def test_right_way_up(p, plates, expected):
    assert Evidence(p, plates).right_way_up is expected


def test_mirror_needs_certain_readings():
    assert Evidence(1, [plate("mirrored")]).mirror == "mirrored"
    assert Evidence(1, [plate("mirrored", by="confidence")]).mirror == "unverified"
    assert Evidence(1, [plate(), plate("mirrored")]).mirror == "unverified"


@pytest.mark.parametrize("a,b,limit,expected", [
    ("MH12AB1234", "MH12AB1234", 0, True), ("MH12AB1234", "MH12A81234", 1, True), ("MH12AB1234", "MH12AB123", 1, True),
    ("MH12AB1234", "MH12A8I234", 1, False), ("MH12AB1234", "GJ01XY9876", 2, False), ("AB", "ABCDE", 2, False),
])
def test_edit_distance(a, b, limit, expected):
    assert edit_distance_at_most(a, b, limit) is expected


def grouped(plates_of):
    uf = UnionFind()
    n = link_vehicles(uf, plates_of)
    return {k: uf.find(k) for k in plates_of}, n


def test_same_plate_links_photos_far_apart():
    g, n = grouped({"v_p_i_1": [plate()], "v_p_i_900": [plate()], "v_p_i_2": [plate(text="GJ01XY9876")]})
    assert g["v_p_i_1"] == g["v_p_i_900"] != g["v_p_i_2"] and n == 2


def test_misread_links_only_neighbouring_photos():
    off = plate(text="MH12A81234", by="confidence", conf=0.8)
    assert len(set(grouped({"v_p_i_1": [plate()], "v_p_i_3": [off]})[0].values())) == 1
    assert len(set(grouped({"v_p_i_1": [plate()], "v_p_i_300": [off]})[0].values())) == 2


def test_fleet_of_similar_plates_is_not_one_vehicle():
    buses = {f"v_p_i_{i}": [plate(text=t)] for i, t in enumerate(["GJ18Z9078", "GJ18Z5098", "GJ18Z5193", "GJ18Z6194"])}
    assert len(set(grouped(buses)[0].values())) == 4


def test_jpeg_suffix_does_not_hide_the_photo_number():
    off = plate(text="MH12A81234", by="confidence", conf=0.8)
    assert len(set(grouped({"v_p_i_3420_jpeg": [plate()], "v_p_i_3421": [off]})[0].values())) == 1


def rec(name, part="train", boxes=((1, 1, 9, 9),)):
    return Record(Path(part) / name, 640, 640, "k", list(boxes))


def test_eval_copy_prefers_confirmed_upright_then_published_test():
    copies = [rec("a", "train"), rec("b", "test"), rec("c", "train"), rec("d", "test")]
    ev = {"a": Evidence(0.9, [plate()]), "b": Evidence(0.99), "c": Evidence(0.99, [plate("mirrored")]), "d": Evidence(0.1, [plate()])}
    assert pick_eval_copy(copies, ev)[0].path.name == "a"
    ev["a"] = Evidence(0.9)
    assert pick_eval_copy(copies, ev) == (copies[1], "unverified")


def test_no_eval_copy_if_all_mirrored_turned_or_empty():
    copies = [rec("a"), rec("b"), rec("c", boxes=())]
    ev = {"a": Evidence(0.99, [plate("mirrored")]), "b": Evidence(0.2, [plate()]), "c": Evidence(0.99, [plate()])}
    assert pick_eval_copy(copies, ev) is None
