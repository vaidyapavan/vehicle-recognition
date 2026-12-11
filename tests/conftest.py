"""The application on an empty test database, with stand-ins for the models."""
from __future__ import annotations

import os

os.environ["VRS_DB_NAME"] = "vrs_test"      # before anything reads the settings

import io
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image as Pil
from sqlalchemy import text

NUMBERS = {0: "", 1: "MH12AB1234", 2: "MH12AB1235", 3: "KA05XY9999", 4: "NOTVALID", 5: "GJ01CD5678"}


def png(number: int = 1, look: int = 1, sure: bool = True, vehicle: bool = True, size=(320, 240)) -> bytes:
    """A photo whose first pixels tell the stand-in models what to see. `look` is what the vehicle looks like."""
    im = np.random.default_rng().integers(0, 255, (size[1], size[0], 3), np.uint8)
    im[0, 0] = (number, look, 1)
    im[0, 1] = (int(sure), int(vehicle), 0)
    buf = io.BytesIO()
    Pil.fromarray(im[..., ::-1]).save(buf, "PNG")       # the application reads photos as BGR
    return buf.getvalue()


class FakeMatcher:
    """Reads the first pixels instead of looking at the photo."""

    name = "fake_v1"

    def look(self, image):
        from src.anpr.pipeline import PlateResult
        from src.detection.vehicle_detector import Vehicle

        number, look = NUMBERS.get(int(image[0, 0, 0]), ""), int(image[0, 0, 1])
        sure, vehicle = bool(image[0, 1, 0]), bool(image[0, 1, 1])
        valid = bool(number) and number != "NOTVALID"
        plate = PlateResult((100.0, 150.0, 160.0, 170.0), 0.9, number, 0.95 if sure else 0.3, valid, valid and sure, number) if number else None
        # Looks 1 and 2 are nothing alike; look 3 is halfway.
        vector = {1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}.get(look, np.array([0.6, 0.6]))
        return SimpleNamespace(plate=plate, vehicle=Vehicle((10.0, 10.0, 300.0, 220.0), "truck", 0.9) if vehicle else None, vector=vector if vehicle else None)

    def alike(self, a, b):
        return float(a @ b)

    def decide(self, first, second, visual):
        from src.matching.decide import Thresholds, decide

        return decide(first, second, visual, Thresholds(0.94, 0.35))

    def close(self):
        pass


@pytest.fixture(scope="session")
def _tables():
    from src.config import settings
    from src.db.models import Base
    from src.db.session import engine

    assert settings().database == "vrs_test"
    try:
        engine().connect().close()
    except Exception:
        pytest.skip("the database is not running: scripts/setup.sh")
    Base.metadata.drop_all(engine())
    Base.metadata.create_all(engine())


@pytest.fixture
def app(_tables, tmp_path):
    from src.api.ai import Recogniser
    from src.api.app import create_app
    from src.config import Camera, settings
    from src.db.models import Base
    from src.db.session import engine

    with engine().begin() as c:
        c.execute(text(f"TRUNCATE {', '.join(t.name for t in Base.metadata.sorted_tables)} RESTART IDENTITY CASCADE"))
    still = tmp_path / "camera.png"
    still.write_bytes(png(1))
    cfg = replace(settings(), images=tmp_path / "images", reports=tmp_path / "reports", max_image_mb=2,
                  cameras=(Camera("Front", str(still)), Camera("Broken", "/nowhere/rtsp-secret")))
    return create_app(cfg, Recogniser(load=FakeMatcher))


@pytest.fixture
def anyone(app):
    """Not signed in."""
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as c:
        assert app.state.ai.wait(5)
        yield c


@pytest.fixture
def client(anyone):
    """Signed in as Asha."""
    auth = anyone.app.state.auth
    anyone.cookies.set(auth.name, auth.cookie("Asha"))
    return anyone
