"""Проверки живости и готовности сервиса."""
from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.db import repositories as repo
from backend.db.session import get_db

router = APIRouter(tags=["health"])

_STARTED_AT = time.time()


@router.get("/healthz")
async def healthz() -> dict[str, Any]:
    return {"status": "ok", "uptime_seconds": round(time.time() - _STARTED_AT, 1)}


@router.get("/health")
async def health(session: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    settings = get_settings()
    checks: dict[str, Any] = {}
    database_ok = True
    try:
        await session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001
        database_ok = False
        checks["database"] = f"error: {exc}"
    try:
        checks["knowledge_base"] = await repo.count_knowledge_base(session)
        checks["glossary"] = await repo.count_glossary(session)
        checks["cache"] = await repo.cache_stats(session)
    except Exception as exc:  # noqa: BLE001
        checks["data"] = f"error: {exc}"
    return {
        "status": "ok" if database_ok else "degraded",
        "version": settings.version,
        "env": settings.env,
        "provider": settings.llm_provider,
        "vector_backend": settings.vector_backend,
        "checks": checks,
        "uptime_seconds": round(time.time() - _STARTED_AT, 1),
    }
