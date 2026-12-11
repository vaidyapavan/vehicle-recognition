"""Connections to the database."""
from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings


@lru_cache
def engine() -> Engine:
    # pool_pre_ping: carry on after the database restarts, instead of failing on a dead connection.
    return create_engine(settings().database_url, pool_pre_ping=True, pool_size=10, max_overflow=20, pool_timeout=10,
                         connect_args={"connect_timeout": 5, "options": "-c timezone=Asia/Kolkata"})


@lru_cache
def _maker() -> sessionmaker[Session]:
    return sessionmaker(engine(), expire_on_commit=False)


def session() -> Session:
    return _maker()()
