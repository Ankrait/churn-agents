"""Создание учётной записи администратора (идемпотентно по email).

Пример:
    python -m scripts.import.create_admin
    python -m scripts.import.create_admin --email boss@example.com --password Secret12345
"""
from __future__ import annotations


import argparse
import asyncio

from backend.core.constants import DEFAULT_ADMIN_EMAIL, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME
from backend.db import repositories as repo
from backend.db.session import get_session_factory, init_db
from backend.utils.security import hash_password, validate_password_strength
from backend.utils.console import force_utf8


async def run(email: str, username: str, password: str, role: str) -> None:
    await init_db()
    validate_password_strength(password)
    async with get_session_factory()() as session:
        existing = await repo.get_user_by_email(session, email)
        if existing is not None:
            print(f"Пользователь уже существует: {existing.email} (роль {existing.role})")
            return
        user = await repo.create_user(
            session,
            email=email,
            username=username,
            hashed_password=hash_password(password),
            role=role,
        )
    print(f"Создан пользователь: {user.email} (роль {user.role})")


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Создание администратора")
    parser.add_argument("--email", type=str, default=DEFAULT_ADMIN_EMAIL)
    parser.add_argument("--username", type=str, default=DEFAULT_ADMIN_USERNAME)
    parser.add_argument("--password", type=str, default=DEFAULT_ADMIN_PASSWORD)
    parser.add_argument("--role", type=str, default="admin", choices=["user", "editor", "admin"])
    args = parser.parse_args()
    asyncio.run(run(args.email, args.username, args.password, args.role))


if __name__ == "__main__":
    main()
