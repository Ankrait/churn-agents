"""Администрирование: статистика, кэш, база знаний, глоссарий, здоровье LLM."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import require_editor, require_roles
from backend.api.schemas import GlossaryEntryIn, KnowledgeBaseIn
from backend.core.config import get_settings
from backend.core.constants import EVAL_MODES
from backend.db import repositories as repo
from backend.db.models import User
from backend.db.session import get_db
from backend.hitl.active_learning import active_learning
from backend.retrieval.service import retrieval_service
from backend.utils import llm_client

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/stats")
async def stats(
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(require_editor),
) -> dict[str, Any]:
    settings = get_settings()
    return {
        "users": await repo.count_users(session),
        "tasks": await repo.count_tasks(session),
        "task_statuses": await repo.task_status_stats(session),
        "knowledge_base": await repo.count_knowledge_base(session),
        "glossary": await repo.count_glossary(session),
        "cache": await repo.cache_stats(session),
        "active_learning": await active_learning.stats(session),
        "retrieval": await retrieval_service.stats(session),
        "llm_provider": settings.llm_provider,
        "llm_fallback": settings.llm_fallback,
        "vector_backend": settings.vector_backend,
        "eval_modes": list(EVAL_MODES),
        "auth_required": settings.auth_required,
        "env": settings.env,
        "version": settings.version,
    }


@router.get("/cache")
async def cache_info(
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(require_editor),
) -> dict[str, Any]:
    return {"backend": get_settings().cache_backend, **await repo.cache_stats(session)}


@router.delete("/cache")
async def cache_clear(
    session: AsyncSession = Depends(get_db),
    user: User = Depends(require_roles("admin")),
) -> dict[str, Any]:
    removed = await repo.cache_clear(session)
    return {"removed": removed, "entries": 0}


@router.get("/kb")
async def kb_info(
    limit: int = Query(default=20, ge=1, le=200),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(require_editor),
) -> dict[str, Any]:
    rows = await repo.fetch_knowledge_cases(session, limit=limit)
    return {
        "total": await repo.count_knowledge_base(session),
        "items": [
            {
                "case_id": row.case_id,
                "task_type": row.task_type,
                "problem_type": row.problem_type,
                "best_model": row.best_model,
                "metrics": row.metrics_json,
                "description": row.description,
            }
            for row in rows
        ],
        "retrieval": await retrieval_service.stats(session),
    }


@router.post("/kb/reindex")
async def kb_reindex(
    user: User = Depends(require_editor),
) -> dict[str, Any]:
    retrieval_service.invalidate()
    return {"status": "invalidated", "message": "Индекс будет пересобран при следующем запросе"}


@router.post("/kb")
async def kb_add(
    cases: list[KnowledgeBaseIn],
    session: AsyncSession = Depends(get_db),
    user: User = Depends(require_editor),
) -> dict[str, Any]:
    if not cases:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Список кейсов пуст"
        )
    added = await repo.insert_knowledge_cases(session, [case.model_dump() for case in cases])
    retrieval_service.invalidate()
    return {"added": added, "total": await repo.count_knowledge_base(session)}


@router.get("/glossary")
async def glossary_list(
    query: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=500),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(require_editor),
) -> dict[str, Any]:
    rows = await repo.search_glossary(session, query=query, limit=limit)
    return {
        "total": await repo.count_glossary(session),
        "items": [
            {
                "term": row.term,
                "definition": row.definition,
                "category": row.category,
            }
            for row in rows
        ],
    }


@router.post("/glossary")
async def glossary_add(
    entries: list[GlossaryEntryIn],
    session: AsyncSession = Depends(get_db),
    user: User = Depends(require_editor),
) -> dict[str, Any]:
    if not entries:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Список терминов пуст"
        )
    added = await repo.upsert_glossary(session, [entry.model_dump() for entry in entries])
    return {"added": added, "total": await repo.count_glossary(session)}


@router.get("/llm/health")
async def llm_health(
    user: Optional[User] = Depends(require_editor),
) -> dict[str, Any]:
    result = await llm_client.health()
    return result or {"status": "unavailable"}
