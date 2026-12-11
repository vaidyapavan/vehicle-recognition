"""Errors that reach the operator. Each has a code for the log and a message in plain words."""
from __future__ import annotations


class AppError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.extra = status, code, message, extra


def not_found(what: str) -> AppError:
    return AppError(404, "NOT_FOUND", f"That {what} does not exist. It may have been deleted.")


def changed() -> AppError:
    return AppError(409, "CONFLICT", "Someone else changed this record while you were editing it. Reload it and try again.")
