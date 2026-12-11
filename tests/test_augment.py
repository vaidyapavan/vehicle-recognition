import warnings

import numpy as np
import pytest

A = pytest.importorskip("albumentations")

from src.detection.augment import plate_augmentations  # noqa: E402


def test_settings_survive_the_save_and_reload_that_ultralytics_does():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for t in plate_augmentations():
            saved = A.to_dict(t)
            assert A.to_dict(A.from_dict(saved))["transform"] == saved["transform"]


def test_no_flips_or_turns():
    for t in plate_augmentations():
        for x in getattr(t, "transforms", [t]):
            assert isinstance(x, A.ImageOnlyTransform)


def test_grey_images_get_a_tint():
    out = A.Compose(plate_augmentations()[:1], seed=0)
    grey = np.full((64, 64, 3), 128, np.uint8)
    tinted = sum(np.ptp(out(image=grey)["image"].reshape(-1, 3).mean(0)) > 5 for _ in range(50))
    assert 10 < tinted < 45
