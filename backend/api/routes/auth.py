"""Регистрация, вход и профиль пользователя."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_current_user
from backend.api.schemas import LoginRequest, RegisterRequest, TokenResponse, UserOut
from backend.core.config import get_settings
from backend.db import repositories as repo
from backend.db.models import User
from backend.db.session import get_db
from backend.utils.security import (
    create_access_token,
    get_password_hash,
    validate_password_strength,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _token_payload(user: User) -> TokenResponse:
    settings = get_settings()
    token = create_access_token(
        {"sub": user.id, "email": user.email, "role": user.role, "username": user.username}
    )
    return TokenResponse(
        access_token=token,
        expires_in=settings.jwt_expiration_minutes * 60,
        user=UserOut.model_validate(user),
    )


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest, session: AsyncSession = Depends(get_db)
) -> TokenResponse:
    if await repo.get_user_by_email(session, payload.email) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Пользователь с таким email уже существует"
        )
    try:
        validate_password_strength(payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    user = await repo.create_user(
        session,
        email=payload.email,
        username=payload.username,
        hashed_password=get_password_hash(payload.password),
        role="user",
    )
    return _token_payload(user)


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest, session: AsyncSession = Depends(get_db)
) -> TokenResponse:
    user = await repo.get_user_by_email(session, payload.email)
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный email или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Учётная запись отключена")
    return _token_payload(user)


@router.get("/me", response_model=UserOut)
async def me(user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(user)
