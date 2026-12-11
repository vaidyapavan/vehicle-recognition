"""Give someone a new password when they forget theirs. Run in `vrs`.

    python -I scripts/reset_password.py <username>

Set VRS_DB_NAME=vrs_demo first for the demonstration copy.
"""
from __future__ import annotations

import sys
from getpass import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from src.api.auth import hash_password  # noqa: E402
from src.db.models import User  # noqa: E402
from src.db.session import session  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with session() as s:
        user = s.scalar(select(User).where(User.username == sys.argv[1].lower()))
        if user is None:
            raise SystemExit("There is no such user. The users are: " + (", ".join(s.scalars(select(User.username).order_by(User.username))) or "none"))
        password = getpass(f"New password for {user.name}: ")
        if len(password) < 8 or password != getpass("Again: "):
            raise SystemExit("Not changed. It needs at least 8 characters, typed the same both times.")
        user.password_hash = hash_password(password)
        s.commit()
        print("Changed.")


if __name__ == "__main__":
    main()
