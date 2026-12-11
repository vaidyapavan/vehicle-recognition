"""Accounts and sign-in. Each operator has an account, and their name goes on the records they change."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import threading
import time

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.errors import AppError
from src.db.models import User
from src.reports.stats import CRUD_OPERATOR

HOURS = 14          # a long shift
MAX_TRIES, TRY_WINDOW = 8, 300


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def is_password(password: str, stored: str) -> bool:
    salt, _, digest = stored.partition("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)).hex(), digest)


NOBODY = hash_password(os.urandom(16).hex())     # checked when the username is unknown, so both answers take equally long


class Auth:
    def __init__(self, secret: str, database: str) -> None:
        self._key = hashlib.sha256(b"vrs session\0" + secret.encode()).digest()
        # Browsers share cookies between ports, so the demonstration copy needs a cookie of its own.
        self.name = "vrs_session" if database == "vrs" else f"session_{database}"
        self._tries: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def sign_up(self, s: Session, username: str, name: str, password: str) -> User:
        """Make an account."""
        if s.scalar(select(User.id).where(User.username == username)):
            raise AppError(409, "USERNAME_TAKEN", "That username is taken. Choose another, or sign in if it is yours.")
        # Records show the name, so two people must not share one.
        if name.casefold() == CRUD_OPERATOR.casefold() or s.scalar(select(User.id).where(func.lower(User.name) == name.lower())):
            raise AppError(409, "NAME_TAKEN", "Someone already uses that name. Add your surname or initial.")
        user = User(username=username, name=name, password_hash=hash_password(password))
        s.add(user)
        s.commit()
        return user

    def sign_in(self, s: Session, username: str, password: str) -> User:
        """Check the password. Too many wrong ones lock that account for a while."""
        now = time.monotonic()
        with self._lock:
            self._tries = {u: new for u, old in self._tries.items() if (new := [t for t in old if now - t < TRY_WINDOW])}
            tries = self._tries.setdefault(username, [])
            if len(tries) >= MAX_TRIES:
                raise AppError(429, "TOO_MANY_TRIES", "Too many wrong passwords. Wait five minutes and try again.")
            tries.append(now)
        user = s.scalar(select(User).where(User.username == username))
        if not is_password(password, user.password_hash if user else NOBODY) or user is None:
            raise AppError(401, "WRONG_PASSWORD", "That username or password is not right.")
        with self._lock:
            self._tries.pop(username, None)
        return user

    def cookie(self, operator: str) -> str:
        body = base64.urlsafe_b64encode(f"{int(time.time()) + HOURS * 3600}|{operator}".encode()).decode()
        return f"{body}.{self._sign(body)}"

    def operator(self, cookie: str | None) -> str | None:
        """Who a cookie belongs to. None if it is not valid."""
        body, _, sign = (cookie or "").partition(".")
        if not body or not hmac.compare_digest(sign.encode(), self._sign(body).encode()):
            return None
        until, _, name = base64.urlsafe_b64decode(body).decode().partition("|")
        return name if int(until) > time.time() else None

    def _sign(self, body: str) -> str:
        return hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest()


def operator(request: Request) -> str:
    """The signed-in operator. Every route that shows or changes records depends on this."""
    auth = request.app.state.auth
    name = auth.operator(request.cookies.get(auth.name))
    if name is None:
        raise AppError(401, "SIGN_IN", "Sign in to continue.")
    if request.method not in ("GET", "HEAD") and (origin := request.headers.get("origin")):
        if origin.partition("://")[2] != request.headers.get("host"):
            raise AppError(403, "WRONG_ORIGIN", "This request came from another site.")
    return name
