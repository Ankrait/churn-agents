"""История задач прогнозирования и логи рассуждений агентов."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_optional_user
from backend.api.schemas import TaskDetail, TaskListResponse, TaskOut
from backend.db import repositories as repo
from backend.db.models import ForecastTask, User
from backend.db.session import get_db

router = APIRouter(prefix="/tasks", tags=["tasks"])


def _check_access(task: ForecastTask, user: Optional[User]) -> None:
    if user is None or user.role == "admin":
        return
    if task.user_id and task.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Нет доступа к задаче")


@router.get("", response_model=TaskListResponse)
async def list_tasks(
    limit: int = Query(default=50, ge=1, le=200),
    task_status: Optional[str] = Query(default=None, alias="status"),
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> TaskListResponse:
    rows = await repo.list_tasks(session, limit=limit, status=task_status)
    visible = [
        row
        for row in rows
        if user is None or user.role == "admin" or not row.user_id or row.user_id == user.id
    ]
    items = [TaskOut.model_validate(row) for row in visible]
    return TaskListResponse(items=items, total=len(items))


@router.get("/{task_id}", response_model=TaskDetail)
async def get_task(
    task_id: str,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> TaskDetail:
    task = await repo.get_task(session, task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Задача не найдена")
    _check_access(task, user)
    reasoning = ((task.state_json or {}).get("reasoning_log")) or []
    detail = TaskDetail.model_validate(task)
    detail.report = task.result_json
    detail.reasoning_log = list(reasoning)
    return detail


@router.get("/{task_id}/report")
async def get_report(
    task_id: str,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    task = await repo.get_task(session, task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Задача не найдена")
    _check_access(task, user)
    return {
        "task_id": task.id,
        "status": task.status,
        "report": task.result_json or {},
        "error": task.error,
    }


@router.get("/{task_id}/reasoning")
async def get_reasoning(
    task_id: str,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
) -> dict[str, Any]:
    task = await repo.get_task(session, task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Задача не найдена")
    _check_access(task, user)
    logs = await repo.get_reasoning_logs(session, task_id)
    tree = await repo.get_reasoning_tree(session, task_id)
    return {
        "task_id": task_id,
        "count": len(logs),
        "logs": [_log(row) for row in logs],
        "tree": tree,
    }


def _log(row) -> dict[str, Any]:
    return {
        "id": row.id,
        "span_id": row.span_id,
        "parent_id": row.parent_id,
        "agent_name": row.agent_name,
        "step": row.step,
        "input_summary": row.input_summary,
        "output_summary": row.output_summary,
        "model_name": row.model_name,
        "parameters": row.parameters_json,
        "status": row.status,
        "tokens": row.tokens,
        "latency_ms": row.latency_ms,
        "started_at": row.started_at,
        "finished_at": row.finished_at,
    }
