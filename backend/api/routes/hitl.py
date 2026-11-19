"""HITL: подтверждение решений агентов и активное обучение."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_optional_user
from backend.api.schemas import (
    ActiveLearningConfirmRequest,
    ActiveLearningItemOut,
    ActiveLearningRejectRequest,
    ForecastResponse,
    HitlResolveRequest,
    StateSummary,
)
from backend.db import repositories as repo
from backend.db.models import ActiveLearningItem, User
from backend.db.session import get_db
from backend.hitl.active_learning import active_learning
from backend.hitl.feedback import feedback_service
from backend.services.pipeline import PipelineError, pipeline_service

router = APIRouter(prefix="/hitl", tags=["hitl"])


def _reviewer(user: Optional[User]) -> str:
    if user is None:
        return "anonymous"
    if user.role not in {"editor", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Подтверждать решения может только editor или admin",
        )
    return user.username


def _item_out(item: ActiveLearningItem) -> ActiveLearningItemOut:
    return ActiveLearningItemOut(
        id=item.id,
        task_id=item.task_id,
        row_index=item.row_index,
        features=item.features_json or {},
        predicted_label=item.predicted_label,
        probability=item.probability,
        uncertainty=item.uncertainty,
        status=item.status,
        corrected_label=item.corrected_label,
        reviewer=item.reviewer,
        created_at=item.created_at,
        resolved_at=item.resolved_at,
    )


@router.get("/pending")
async def pending_requests(
    limit: int = Query(default=50, ge=1, le=200),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    rows = await repo.list_hitl_requests(session, status="pending", limit=limit)
    return {
        "count": len(rows),
        "items": [
            {
                "id": row.id,
                "task_id": row.task_id,
                "reason": row.reason,
                "options": row.options_json,
                "status": row.status,
                "created_at": row.created_at,
            }
            for row in rows
        ],
    }


@router.post("/{task_id}/resolve", response_model=ForecastResponse)
async def resolve_request(
    task_id: str,
    payload: HitlResolveRequest,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> ForecastResponse:
    _reviewer(user)
    resolution: dict[str, Any] = {"action": payload.action, "comment": payload.comment}
    if payload.model_type:
        resolution["model_type"] = payload.model_type
    if payload.threshold is not None:
        resolution["threshold"] = payload.threshold
    try:
        state = await pipeline_service.resume(session, task_id, resolution)
    except PipelineError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return ForecastResponse(
        task_id=state.task_id,
        status=state.status,
        state=StateSummary(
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
        ),
        report=state.final_report,
        reasoning_log=list(state.reasoning_log),
    )


@router.get("/active-learning")
async def list_active_learning(
    item_status: str = Query(default="pending", alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    rows = await repo.list_active_learning_items(session, status=item_status, limit=limit)
    stats = await active_learning.stats(session)
    return {
        "count": len(rows),
        "stats": stats,
        "items": [_item_out(row).model_dump() for row in rows],
    }


@router.post("/active-learning/{item_id}/confirm", response_model=ActiveLearningItemOut)
async def confirm_active_learning(
    item_id: str,
    payload: ActiveLearningConfirmRequest,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> ActiveLearningItemOut:
    reviewer = _reviewer(user)
    item = await feedback_service.confirm(
        session,
        item_id,
        corrected_label=payload.corrected_label,
        reviewer=reviewer,
        comment=payload.comment,
        user_id=user.id if user else None,
        add_to_kb=payload.add_to_kb,
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Элемент не найден или уже обработан",
        )
    return _item_out(item)


@router.post("/active-learning/{item_id}/reject", response_model=ActiveLearningItemOut)
async def reject_active_learning(
    item_id: str,
    payload: ActiveLearningRejectRequest,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> ActiveLearningItemOut:
    reviewer = _reviewer(user)
    item = await feedback_service.reject(
        session, item_id, reviewer=reviewer, comment=payload.comment
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Элемент не найден или уже обработан",
        )
    return _item_out(item)


@router.get("/feedback")
async def list_feedback(
    limit: int = Query(default=100, ge=1, le=500),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    rows = await repo.list_feedback(session, limit=limit)
    return {
        "count": len(rows),
        "items": [
            {
                "id": row.id,
                "task_id": row.task_id,
                "item_id": row.item_id,
                "predicted_label": row.predicted_label,
                "corrected_label": row.corrected_label,
                "comment": row.comment,
                "applied_to_kb": row.applied_to_kb,
                "created_at": row.created_at,
            }
            for row in rows
        ],
    }
