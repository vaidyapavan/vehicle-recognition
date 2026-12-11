"""Settings from .env and configs/app.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str]:
    """.env, with real environment variables taking priority."""
    out: dict[str, str] = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return {**out, **{k: v for k, v in os.environ.items() if k.startswith("VRS_")}}


@dataclass(frozen=True)
class Camera:
    name: str
    source: str | int       # an RTSP address, a USB camera number, or a file


@dataclass(frozen=True)
class Settings:
    database_url: str
    database: str
    host: str
    port: int
    images: Path
    reports: Path
    max_image_mb: int = 15
    allow_sign_up: bool = True
    computer_camera: bool = False
    client: str = ""        # shown on the screens and reports
    cameras: tuple[Camera, ...] = field(default_factory=tuple)

    @property
    def demo(self) -> bool:
        return self.database != "vrs"


@lru_cache
def settings() -> Settings:
    env = _env()
    cfg = yaml.safe_load((ROOT / "configs/app.yaml").read_text()) or {}
    name = env.get("VRS_DB_NAME", "vrs")
    if name not in ("vrs", "vrs_demo", "vrs_test"):
        raise ValueError(f"unknown database {name}")
    url = f"postgresql+psycopg://vrs:{env.get('VRS_DB_PASSWORD', '')}@127.0.0.1:{env.get('VRS_DB_PORT', '5470')}/{name}"
    extra = "" if name == "vrs" else f"_{name.removeprefix('vrs_')}"
    return Settings(
        database_url=url, database=name, host=env.get("VRS_HOST", "127.0.0.1"),
        port=int(env.get("VRS_PORT", "8770")), images=ROOT / f"data/site{extra}", reports=ROOT / f"reports{extra}",
        max_image_mb=int(cfg.get("max_image_mb", 15)), allow_sign_up=bool(cfg.get("allow_sign_up", True)),
        client=env.get("VRS_CLIENT", ""), computer_camera=bool(cfg.get("computer_camera", False)),
        cameras=tuple(Camera(c["name"], c["source"]) for c in cfg.get("cameras") or []))
