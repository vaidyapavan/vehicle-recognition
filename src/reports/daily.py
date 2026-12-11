"""Make the daily report.   python -m src.reports.daily --date 2026-12-11"""
from __future__ import annotations

import argparse
import datetime as dt

from src.api.common import now
from src.api.store import PhotoStore
from src.config import settings
from src.db.session import session
from src.reports import build


def main(kind: str = "daily") -> None:
    p = argparse.ArgumentParser(description=__doc__)
    if kind == "daily":
        p.add_argument("--date", type=dt.date.fromisoformat, default=now().date())
    args = p.parse_args()
    cfg = settings()
    with session() as s:
        for f in build.make(s, PhotoStore(cfg.images), cfg, kind, getattr(args, "date", None)):
            print(f)


if __name__ == "__main__":
    main()
