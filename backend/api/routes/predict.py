"""Запуск прогноза, инференс по артефакту и ансамбль моделей."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_optional_user
from backend.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    EnsembleRequest,
    ForecastRequest,
    ForecastResponse,
    StateSummary,
)
from backend.core.config import get_settings
from backend.db import repositories as repo
from backend.db.models import User
from backend.db.session import get_db, get_session_factory
from backend.services.ensemble import EnsembleError, run_ensemble
from backend.services.inference import InferenceError, load_artifact, predict_frame, predict_file
from backend.services.pipeline import PipelineError, PipelineParams, pipeline_service, resolve_dataset_path
from backend.utils.logging import get_logger

router = APIRouter(tags=["predict"])
logger = get_logger(__name__)


def _state_summary(state) -> StateSummary:
    return StateSummary(
        task_id=state.task_id,
        status=state.status,
        model_type=state.model_type,
        metrics=state.metrics,
        critic_score=state.critic_score,
        critic_passed=state.critic_passed,
        critic_failed=state.critic_failed,
        validation_passed=state.validation_passed,
        validation_issues=list(state.validation_issues),
        editor_changed=state.editor_changed,
        editor_rolled_back=state.editor_rolled_back,
        iterations=state.iterations,
        budget=state.budget,
        stopped_reason=state.stopped_reason,
        eval_mode=state.eval_mode,
        hitl_requested=state.hitl_requested,
        hitl_reason=state.hitl_reason,
        error=state.error,
    )


def _response(state, *, cached: bool, queued: bool = False) -> ForecastResponse:
    return ForecastResponse(
        task_id=state.task_id,
        status=state.status,
        cached=cached,
        queued=queued,
        state=_state_summary(state),
        report=state.final_report,
        reasoning_log=list(state.reasoning_log),
        rag_context=list(state.rag_context),
    )


def _params(payload: ForecastRequest) -> PipelineParams:
    return PipelineParams(
        dataset_path=payload.dataset_path,
        target_column=payload.target_column,
        task_type=payload.task_type,
        problem_type=payload.problem_type,
        title=payload.title,
        eval_mode=payload.eval_mode,
        allow_hitl=payload.allow_hitl,
        allow_active_learning=payload.allow_active_learning,
        horizon=payload.horizon,
        freq=payload.freq,
        threshold=payload.threshold,
    )


async def _execute_in_background(
    state, *, allow_active_learning: bool = True
) -> None:
    factory = get_session_factory()
    try:
        async with factory() as session:
            await pipeline_service.execute(
                session, state, allow_active_learning=allow_active_learning
            )
    except Exception as exc:  # noqa: BLE001 — ошибка фиксируется в задаче
        logger.exception("background_pipeline_failed: %s", exc)
        try:
            async with factory() as session:
                await repo.update_task(
                    session,
                    state.task_id,
                    status="failed",
                    error=str(exc),
                )
        except Exception:  # noqa: BLE001
            logger.exception("background_task_update_failed")


@router.post("/predict", response_model=ForecastResponse)
async def predict(
    payload: ForecastRequest,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> ForecastResponse:
    params = _params(payload)
    try:
        state, cached = await pipeline_service.create_task(
            session, params, user_id=user.id if user else None, force=payload.force
        )
    except PipelineError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if cached:
        return _response(state, cached=True)

    if payload.async_mode:
        settings = get_settings()
        if settings.worker_mode == "celery":
            try:
                from backend.worker.tasks import run_forecast

                run_forecast.delay(state.task_id)
            except Exception as exc:  # noqa: BLE001 — брокер может быть недоступен
                logger.warning("celery_dispatch_failed: %s", exc)
                asyncio.create_task(
                    _execute_in_background(
                        state, allow_active_learning=payload.allow_active_learning
                    )
                )
        else:
            asyncio.create_task(
                _execute_in_background(
                    state, allow_active_learning=payload.allow_active_learning
                )
            )
        state.status = "queued"
        return _response(state, cached=False, queued=True)

    state = await pipeline_service.execute(
        session, state, allow_active_learning=payload.allow_active_learning
    )
    return _response(state, cached=False)


def _resolve_artifact_path(raw_path: str) -> Path:
    settings = get_settings()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = settings.base_dir / candidate
    candidate = candidate.resolve()
    roots = [settings.artifacts_path.resolve(), settings.data_path.resolve()]
    if not any(root == candidate or root in candidate.parents for root in roots):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Артефакт модели должен находиться в каталоге data/ проекта",
        )
    return candidate


@router.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(
    payload: BatchPredictRequest,
    user: Optional[User] = Depends(get_optional_user),
) -> BatchPredictResponse:
    model_path = _resolve_artifact_path(payload.model_path)
    if not payload.records and not payload.batch_path:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Передайте records или batch_path",
        )
    try:
        if payload.records:
            import pandas as pd

            artifact = load_artifact(model_path)
            predictions = predict_frame(
                artifact, pd.DataFrame(payload.records), threshold=payload.threshold
            )
        else:
            assert payload.batch_path is not None
            batch_path = _resolve_artifact_path(payload.batch_path)
            predictions = predict_file(
                model_path, batch_path, threshold=payload.threshold
            )
    except InferenceError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return BatchPredictResponse(
        model_path=str(model_path), count=len(predictions), predictions=predictions
    )


def _resolve_prepared_path(raw_path: Optional[str]) -> Optional[str]:
    if not raw_path:
        return None
    return str(_resolve_artifact_path(raw_path))


@router.post("/predict/ensemble")
async def predict_ensemble(
    payload: EnsembleRequest,
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    prepared_path = _resolve_prepared_path(payload.prepared_path)
    dataset_path: Optional[str] = None
    if payload.dataset_path:
        try:
            dataset_path = str(resolve_dataset_path(payload.dataset_path))
        except PipelineError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    if not prepared_path and not dataset_path:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Передайте prepared_path или dataset_path",
        )
    try:
        result = await asyncio.to_thread(
            run_ensemble,
            prepared_path=prepared_path,
            dataset_path=dataset_path,
            target_column=payload.target_column,
            tools=payload.tools,
            threshold=payload.threshold,
        )
    except EnsembleError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return result
