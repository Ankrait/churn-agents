"""Пароли (bcrypt) и JWT (HS256, PyJWT)."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import bcrypt
import jwt
from fastapi import HTTPException, status

from backend.core.config import get_settings

MAX_PASSWORD_BYTES = 72


class PasswordTooLongError(ValueError):
    pass


def _encode_password(password: str) -> bytes:
    raw = password.encode("utf-8")
    if len(raw) > MAX_PASSWORD_BYTES:
        raise PasswordTooLongError(
            f"Пароль не должен превышать {MAX_PASSWORD_BYTES} байт в UTF-8"
        )
    return raw


def get_password_hash(password: str) -> str:
    return bcrypt.hashpw(_encode_password(password), bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(_encode_password(password), hashed_password.encode("utf-8"))
    except (ValueError, TypeError, PasswordTooLongError):
        return False


# Совместимые имена
hash_password = get_password_hash


def validate_password_strength(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Пароль должен содержать минимум 8 символов")
    if not re.search(r"\d", password):
        raise ValueError("Пароль должен содержать хотя бы одну цифру")
    if not re.search(r"[A-ZА-ЯЁ]", password):
        raise ValueError("Пароль должен содержать хотя бы одну заглавную букву")
    _encode_password(password)
    return password


def create_access_token(
    data: dict[str, Any],
    expires_delta: Optional[timedelta] = None,
    ttl_minutes: Optional[int] = None,
) -> str:
    settings = get_settings()
    payload: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(value, (str, int, bool)):
            raise TypeError(f"Недопустимый тип claim '{key}': {type(value).__name__}")
        payload[key] = value
    now = datetime.now(timezone.utc)
    minutes = ttl_minutes if ttl_minutes is not None else settings.jwt_expiration_minutes
    exp = now + (expires_delta or timedelta(minutes=minutes))
    payload.update({"iat": int(now.timestamp()), "exp": int(exp.timestamp())})
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_raw_token(token: str) -> dict[str, Any]:
    settings = get_settings()
    return jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        return decode_raw_token(token)
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Срок действия токена истёк",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Недействительный токен",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


decode_token = decode_access_token


def bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()
