"""Зависимости FastAPI: текущий пользователь, роли, сессия БД."""
from __future__ import annotations

from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.db import repositories as repo
from backend.db.models import User
from backend.db.session import get_db
from backend.utils.security import bearer_token, decode_access_token

bearer_scheme = HTTPBearer(auto_error=False)


async def _user_from_token(
    session: AsyncSession, token: Optional[str]
) -> Optional[User]:
    if not token:
        return None
    try:
        payload = decode_access_token(token)
    except HTTPException:
        raise
    subject = payload.get("sub") or payload.get("user_id")
    if not subject:
        return None
    user = await repo.get_user_by_id(session, str(subject))
    if user is None or not user.is_active:
        return None
    return user


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    session: AsyncSession = Depends(get_db),
) -> User:
    token = credentials.credentials if credentials else bearer_token(
        request.headers.get("Authorization")
    )
    user = await _user_from_token(session, token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def get_optional_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    session: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """Возвращает пользователя, если он авторизован.

    При `AUTH_REQUIRED=true` отсутствие токена — ошибка 401, иначе
    анонимный режим сохраняется для локальной демонстрации.
    """
    token = credentials.credentials if credentials else bearer_token(
        request.headers.get("Authorization")
    )
    user = await _user_from_token(session, token)
    if user is None and get_settings().auth_required:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*roles: str):
    allowed = set(roles)

    async def dependency(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Недостаточно прав. Требуется роль: {', '.join(sorted(allowed))}",
            )
        return user

    return dependency


require_editor = require_roles("editor", "admin")
require_admin = require_roles("admin")
