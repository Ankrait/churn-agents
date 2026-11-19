"""Тесты паролей, JWT и проверки ролей."""
from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi import HTTPException

from backend.db.models import User
from backend.utils.security import (
    PasswordTooLongError,
    bearer_token,
    create_access_token,
    decode_access_token,
    get_password_hash,
    validate_password_strength,
    verify_password,
)


def test_password_hash_and_verify() -> None:
    hashed = get_password_hash("Admin12345")
    assert hashed != "Admin12345"
    assert verify_password("Admin12345", hashed)
    assert not verify_password("Wrong12345", hashed)
    assert not verify_password("Admin12345", "not-a-hash")


def test_password_length_limit() -> None:
    with pytest.raises(PasswordTooLongError):
        get_password_hash("a" * 73)
    assert not verify_password("a" * 73, get_password_hash("Admin12345"))


@pytest.mark.parametrize(
    "password, valid",
    [
        ("Admin12345", True),
        ("short1A", False),
        ("alllowercase1", False),
        ("NoDigitsHere", False),
        ("ValidPass9", True),
    ],
)
def test_password_strength(password: str, valid: bool) -> None:
    if valid:
        assert validate_password_strength(password) == password
    else:
        with pytest.raises(ValueError):
            validate_password_strength(password)


def test_access_token_roundtrip() -> None:
    token = create_access_token({"sub": "usr_1", "role": "admin"})
    payload = decode_access_token(token)
    assert payload["sub"] == "usr_1"
    assert payload["role"] == "admin"
    assert "exp" in payload and "iat" in payload


def test_expired_token_raises() -> None:
    token = create_access_token({"sub": "usr_1"}, expires_delta=timedelta(seconds=-10))
    with pytest.raises(HTTPException) as exc_info:
        decode_access_token(token)
    assert exc_info.value.status_code == 401
    assert "истёк" in exc_info.value.detail


def test_invalid_token_raises() -> None:
    with pytest.raises(HTTPException) as exc_info:
        decode_access_token("not.a.jwt")
    assert exc_info.value.status_code == 401


def test_non_scalar_claim_rejected() -> None:
    with pytest.raises(TypeError):
        create_access_token({"sub": {"nested": "value"}})


def test_bearer_token_parsing() -> None:
    assert bearer_token("Bearer abc.def") == "abc.def"
    assert bearer_token("bearer   token") == "token"
    assert bearer_token("Basic abc") is None
    assert bearer_token(None) is None
    assert bearer_token("Bearer   ") is None


def test_require_roles_dependency() -> None:
    from backend.api.deps import require_roles

    dependency = require_roles("admin")

    async def call(user: User):
        return await dependency(user)

    admin = User(
        id="u1",
        email="a@example.com",
        username="a",
        hashed_password="x",
        role="admin",
    )
    editor = User(
        id="u2",
        email="e@example.com",
        username="e",
        hashed_password="x",
        role="editor",
    )
    import asyncio

    assert asyncio.run(call(admin)).role == "admin"
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(call(editor))
    assert exc_info.value.status_code == 403
