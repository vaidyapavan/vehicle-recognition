"""Training augmentation for weighbridge conditions: night, rain, fog, motion blur, cheap cameras and colour."""
from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # no version check over the network

import albumentations as A  # noqa: E402


def plate_augmentations() -> list[A.BasicTransform | A.BaseCompose]:
    """Photometric only. Geometry is left to Ultralytics, which also moves the boxes."""
    return [
        # NPDS is all grayscale. Without a tint the detector would never see red, green and blue differ.
        # Same as RGBShift(35), which loses its limits when Ultralytics saves and reloads the settings.
        A.AdditiveNoise(noise_type="uniform", spatial_mode="constant", noise_params={"ranges": [(-0.14, 0.14)] * 3}, p=0.5),
        # Night, dusk and glare
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=(-0.4, 0.25), contrast_limit=(-0.35, 0.3), p=1.0),
            A.RandomGamma(gamma_limit=(60, 220), p=1.0),
        ], p=0.45),
        # Moving vehicles and poor focus
        A.OneOf([
            A.MotionBlur(blur_limit=(3, 11), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.Downscale(scale_range=(0.4, 0.8), p=1.0),
        ], p=0.25),
        # High camera gain at night
        A.OneOf([
            A.GaussNoise(std_range=(0.02, 0.10), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.25),
        A.OneOf([
            A.RandomRain(drop_length=12, blur_value=3, brightness_coefficient=0.85, p=1.0),
            A.RandomFog(fog_coef_range=(0.1, 0.35), p=1.0),
        ], p=0.08),
        A.ImageCompression(quality_range=(40, 95), p=0.2),
    ]
