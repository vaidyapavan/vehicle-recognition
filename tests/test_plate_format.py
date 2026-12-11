import pytest

from src.anpr.plate_format import STATE_CODES, correct_plate, find_plate, is_valid_plate, normalise


def test_normalise():
    assert normalise(" mh-12 ab.1234\n") == "MH12AB1234"
    assert normalise("••") == ""


@pytest.mark.parametrize("text", ["MH12AB1234", "DL1CAB1234", "KA051234", "GJ1A0001", "22BH1234AA", "21BH0001A"])
def test_valid(text):
    assert is_valid_plate(text)


@pytest.mark.parametrize("text", ["", "ZZ12AB1234", "MH12AB123", "MH12ABCD1234", "mh12ab1234", "MH 12 AB 1234", "22BH1234", "12345"])
def test_invalid(text):
    assert not is_valid_plate(text)


@pytest.mark.parametrize("text,expected", [
    ("IND MH12AB1234", "MH12AB1234"),
    ("MH-12\nAB-1234", "MH12AB1234"),
    ("22 BH 1234 AA", "22BH1234AA"),
    ("GJ18 IND CM4057", "GJ18CM4057"),
    ("HORN OK PLEASE", None),
    ("ZZ12AB1234", None),
])
def test_find_plate(text, expected):
    assert find_plate(text) == expected


@pytest.mark.parametrize("raw,expected,changes", [
    ("MH12AB1234", "MH12AB1234", 0),          # already right: never touched
    ("mh 12-ab.1234", "MH12AB1234", 0),
    ("KA051234", "KA051234", 0),              # no series letters
    ("22BH1234AA", "22BH1234AA", 0),
    ("MHI2AB1234", "MH12AB1234", 1),          # I to 1 in the district
    ("MH12A81234", "MH12AB1234", 1),          # 8 to B in the series
    ("MH12AB12B4", "MH12AB1284", 1),          # B to 8 in the number
    ("6J01RU1460", "GJ01RU1460", 1),          # 6 to G in the state
    ("GJO1RU1460", "GJ01RU1460", 1),
    ("GJ188F6659", "GJ18BF6659", 1),
    ("GJ01X00276", "GJ01XQ0276", 1),          # a zero in the series is a Q with its tail missed
    ("GJ1828843", "GJ18Z8843", 1),            # state bus, Z read as 2
    ("GJ01 IND RU1460", "GJ01RU1460", 0),
    ("IND GJ01RU1460", "GJ01RU1460", 0),
    ("228H1234AA", "22BH1234AA", 1),
])
def test_correct_plate(raw, expected, changes):
    p = correct_plate(raw)
    assert (p.text, p.valid, p.changes) == (expected, True, changes)


@pytest.mark.parametrize("raw", ["", "HORN OK PLEASE", "ZZ12AB1234", "1234", "MH12AB1234MH14CD5678XYZ", "GSRTC"])
def test_hopeless_text_is_not_forced_into_a_plate(raw):
    p = correct_plate(raw)
    assert not p.valid and p.text == normalise(raw)


def test_stray_characters_at_the_ends_are_dropped():
    assert correct_plate("XMH12AB1234").text == "MH12AB1234"
    assert correct_plate("MH12AB1234X").dropped == 1


def test_every_valid_plate_is_left_alone():
    import random
    rng = random.Random(0)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    for _ in range(3000):
        state = rng.choice(sorted(STATE_CODES))
        t = state + "".join(rng.choices("123456789", k=rng.choice([1, 2]))) + "".join(rng.choices(letters, k=rng.randint(0, 3))) \
            + "".join(rng.choices("0123456789", k=4))
        p = correct_plate(t)
        assert p.text == t and p.changes == 0 and p.dropped == 0


@pytest.mark.parametrize("raw,expected", [
    ("61 18 BT0049", "GJ18BT0049"),      # 61 can only be GJ
    ("GU36AL2392", "GJ36AL2392"),
    ("0J01UN3591", "GJ01UN3591"),
    ("GJ18D09026", "GJ18DQ9026"),
    ("HHI2AB1234", "MH12AB1234"),
])
def test_state_and_series_look_alikes(raw, expected):
    assert correct_plate(raw).text == expected


@pytest.mark.parametrize("text", ["GJ0PPZ3504", "GJ00AB1234", "GJ0AB1234"])
def test_district_zero_does_not_exist(text):
    assert not is_valid_plate(text)


def test_unclear_state_is_not_guessed():
    assert not correct_plate("0012AB1234").valid       # DD, DL, OD, GJ ... could be any of several


def test_cost_grows_with_the_number_of_corrections():
    assert correct_plate("MH12AB1234").cost == 0 < correct_plate("MHI2AB1234").cost < correct_plate("MHI2A81234").cost
