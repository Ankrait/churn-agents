"""Запуск ablation-оценки и просмотр результатов."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_optional_user
from backend.api.schemas import EvalRunRequest
from backend.core.config import get_settings
from backend.core.constants import EVAL_MODES
from backend.db import repositories as repo
from backend.db.models import User
from backend.db.session import get_db, get_session_factory
from backend.evaluation.runner import EvalConfig, run_evaluation
from backend.services.jobs import jobs

router = APIRouter(prefix="/eval", tags=["eval"])


def _config(payload: EvalRunRequest) -> EvalConfig:
    return EvalConfig(
        modes=payload.modes,
        data_fractions=payload.data_fractions,
        repeats=payload.repeats,
        seed=payload.seed,
        max_rows=payload.max_rows,
        dataset_path=payload.dataset_path,
        target_column=payload.target_column,
    )


@router.get("/modes")
async def eval_modes() -> dict[str, Any]:
    return {
        "modes": [
            {"name": name, **config} for name, config in EVAL_MODES.items()
        ]
    }


@router.post("/run")
async def eval_run(
    payload: EvalRunRequest,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    try:
        result = await run_evaluation(_config(payload), session)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return result


@router.post("/run/async", status_code=status.HTTP_202_ACCEPTED)
async def eval_run_async(
    payload: EvalRunRequest,
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    job_id = jobs.create("eval", meta=payload.model_dump())
    config = _config(payload)
    factory = get_session_factory()

    async def execute() -> dict[str, Any]:
        async with factory() as session:
            return await run_evaluation(
                config,
                session,
                progress=jobs.get(job_id)["progress"] if jobs.get(job_id) else None,
            )

    if get_settings().worker_mode == "celery":
        try:
            from backend.worker.tasks import run_eval

            run_eval.delay(payload.model_dump())
            jobs.update(job_id, status="dispatched", backend="celery")
            return {"job_id": job_id, "status": "queued", "backend": "celery"}
        except Exception as exc:  # noqa: BLE001 — откатываемся на inline-режим
            jobs.update(job_id, error=f"celery_dispatch_failed: {exc}")
    jobs.spawn(job_id, execute)
    return {"job_id": job_id, "status": "queued", "backend": "inline"}


@router.get("/jobs")
async def eval_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    items = jobs.list(kind="eval", limit=limit)
    return {
        "count": len(items),
        "items": [
            {
                "id": job["id"],
                "status": job["status"],
                "progress": len(job["progress"]),
                "created_at": job["created_at"],
                "updated_at": job["updated_at"],
                "error": job["error"],
            }
            for job in items
        ],
    }


@router.get("/jobs/{job_id}")
async def eval_job(
    job_id: str,
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Задание не найдено")
    return job


@router.get("/results")
async def eval_results(
    run_id: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    rows = await repo.list_evaluation_results(session, run_id=run_id, limit=limit)
    return {
        "count": len(rows),
        "items": [
            {
                "id": row.id,
                "run_id": row.run_id,
                "mode": row.mode,
                "model_name": row.model_name,
                "sample_size": row.sample_size,
                "data_fraction": row.data_fraction,
                "metrics": row.metrics_json,
                "agent_metrics": row.agent_metrics_json,
                "created_at": row.created_at,
            }
            for row in rows
        ],
    }
