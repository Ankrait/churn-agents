"""Репозитории для работы с БД: задачи, логи, база знаний, HITL, кэш."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.models import (
    ActiveLearningItem,
    CacheEntry,
    EvaluationResult,
    FeedbackEntry,
    ForecastTask,
    Glossary,
    HITLRequest,
    KnowledgeBase,
    LLMCall,
    ModelComparison,
    ReasoningLog,
    User,
)
from backend.utils.ids import new_id, utcnow


# ── Пользователи ──────────────────────────────────────────────────────────────
async def create_user(
    session: AsyncSession, email: str, username: str, hashed_password: str, role: str = "user"
) -> User:
    user = User(
        id=new_id("usr"),
        email=email.lower().strip(),
        username=username.strip(),
        hashed_password=hashed_password,
        role=role,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user


async def get_user_by_email(session: AsyncSession, email: str) -> Optional[User]:
    result = await session.execute(select(User).where(User.email == email.lower().strip()))
    return result.scalar_one_or_none()


async def get_user_by_id(session: AsyncSession, user_id: str) -> Optional[User]:
    return await session.get(User, user_id)


async def count_users(session: AsyncSession) -> int:
    result = await session.execute(select(func.count()).select_from(User))
    return int(result.scalar_one())


# ── Задачи прогнозирования ────────────────────────────────────────────────────
async def create_forecast_task(
    session: AsyncSession,
    *,
    task_id: str,
    title: str,
    task_type: str,
    target_column: Optional[str],
    horizon: int,
    freq: Optional[str],
    dataset_path: str,
    user_id: Optional[str] = None,
    kind: str = "forecast",
    state: Optional[dict[str, Any]] = None,
    status: str = "pending",
) -> ForecastTask:
    task = ForecastTask(
        id=task_id,
        user_id=user_id,
        kind=kind,
        title=title,
        status=status,
        task_type=task_type,
        target_column=target_column,
        horizon=horizon,
        freq=freq,
        dataset_path=dataset_path,
        state_json=state,
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return task


async def get_task(session: AsyncSession, task_id: str) -> Optional[ForecastTask]:
    return await session.get(ForecastTask, task_id)


async def update_task(
    session: AsyncSession,
    task_id: str,
    *,
    status: Optional[str] = None,
    state: Optional[dict[str, Any]] = None,
    result: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
    problem_type: Optional[str] = None,
) -> None:
    values: dict[str, Any] = {"updated_at": utcnow()}
    if status is not None:
        values["status"] = status
    if state is not None:
        values["state_json"] = state
    if result is not None:
        values["result_json"] = result
    if error is not None:
        values["error"] = error
    if problem_type is not None:
        values["problem_type"] = problem_type
    await session.execute(update(ForecastTask).where(ForecastTask.id == task_id).values(**values))
    await session.commit()


async def claim_pending_task(session: AsyncSession) -> Optional[ForecastTask]:
    """Атомарно захватывает одну pending-задачу для отдельного воркера."""
    result = await session.execute(
        select(ForecastTask)
        .where(ForecastTask.status == "pending")
        .order_by(ForecastTask.created_at)
        .limit(1)
    )
    task = result.scalar_one_or_none()
    if task is None:
        return None
    updated = await session.execute(
        update(ForecastTask)
        .where(ForecastTask.id == task.id, ForecastTask.status == "pending")
        .values(status="running", updated_at=utcnow())
    )
    await session.commit()
    if updated.rowcount == 0:
        return None
    await session.refresh(task)
    return task


async def count_tasks(session: AsyncSession) -> int:
    result = await session.execute(select(func.count()).select_from(ForecastTask))
    return int(result.scalar_one())


async def task_status_stats(session: AsyncSession) -> dict[str, int]:
    result = await session.execute(
        select(ForecastTask.status, func.count()).group_by(ForecastTask.status)
    )
    return {str(status): int(count) for status, count in result.all()}


async def list_tasks(session: AsyncSession, limit: int = 50, status: Optional[str] = None) -> Sequence[ForecastTask]:
    stmt = select(ForecastTask).order_by(ForecastTask.created_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(ForecastTask.status == status)
    result = await session.execute(stmt)
    return result.scalars().all()


# ── Логи рассуждений ──────────────────────────────────────────────────────────
async def add_reasoning_log(
    session: AsyncSession,
    *,
    request_id: str,
    span_id: str,
    parent_id: Optional[str],
    agent_name: str,
    step: str,
    input_summary: str = "",
    output_summary: str = "",
    model_name: Optional[str] = None,
    parameters: Optional[dict[str, Any]] = None,
    status: str = "ok",
    tokens: int = 0,
    latency_ms: float = 0.0,
    started_at: Optional[datetime] = None,
    finished_at: Optional[datetime] = None,
) -> ReasoningLog:
    log = ReasoningLog(
        id=new_id("log"),
        request_id=request_id,
        span_id=span_id,
        parent_id=parent_id,
        agent_name=agent_name,
        step=step,
        input_summary=input_summary[:4000],
        output_summary=output_summary[:8000],
        model_name=model_name,
        parameters_json=parameters or {},
        status=status,
        tokens=tokens,
        latency_ms=latency_ms,
        started_at=started_at or utcnow(),
        finished_at=finished_at or utcnow(),
    )
    session.add(log)
    await session.commit()
    return log


async def get_reasoning_logs(session: AsyncSession, request_id: str) -> Sequence[ReasoningLog]:
    result = await session.execute(
        select(ReasoningLog)
        .where(ReasoningLog.request_id == request_id)
        .order_by(ReasoningLog.started_at, ReasoningLog.id)
    )
    return result.scalars().all()


def _log_to_dict(log: ReasoningLog) -> dict[str, Any]:
    return {
        "id": log.id,
        "span_id": log.span_id,
        "parent_id": log.parent_id,
        "agent_name": log.agent_name,
        "step": log.step,
        "input_summary": log.input_summary,
        "output_summary": log.output_summary,
        "model_name": log.model_name,
        "parameters": log.parameters_json,
        "status": log.status,
        "tokens": log.tokens,
        "latency_ms": log.latency_ms,
        "started_at": log.started_at.isoformat() if log.started_at else None,
        "finished_at": log.finished_at.isoformat() if log.finished_at else None,
        "children": [],
    }


async def get_reasoning_tree(session: AsyncSession, request_id: str) -> list[dict[str, Any]]:
    logs = await get_reasoning_logs(session, request_id)
    nodes = {log.span_id: _log_to_dict(log) for log in logs}
    roots: list[dict[str, Any]] = []
    for log in logs:
        node = nodes[log.span_id]
        parent = nodes.get(log.parent_id) if log.parent_id else None
        if parent is not None:
            parent["children"].append(node)
        else:
            roots.append(node)
    return roots


# ── LLM-вызовы ────────────────────────────────────────────────────────────────
async def add_llm_call(
    session: AsyncSession,
    *,
    request_id: str,
    agent_name: str,
    model_name: str,
    provider: str,
    prompt_hash: str,
    response_hash: str,
    tokens_prompt: int,
    tokens_completion: int,
    latency_ms: float,
    status: str = "ok",
    error: Optional[str] = None,
) -> LLMCall:
    call = LLMCall(
        id=new_id("llm"),
        request_id=request_id,
        agent_name=agent_name,
        model_name=model_name,
        provider=provider,
        prompt_hash=prompt_hash,
        response_hash=response_hash,
        tokens_prompt=tokens_prompt,
        tokens_completion=tokens_completion,
        latency_ms=latency_ms,
        status=status,
        error=error,
    )
    session.add(call)
    await session.commit()
    return call


async def list_llm_calls(session: AsyncSession, request_id: Optional[str] = None, limit: int = 100) -> Sequence[LLMCall]:
    stmt = select(LLMCall).order_by(LLMCall.created_at.desc()).limit(limit)
    if request_id:
        stmt = stmt.where(LLMCall.request_id == request_id)
    result = await session.execute(stmt)
    return result.scalars().all()


# ── База знаний и глоссарий ───────────────────────────────────────────────────
async def count_knowledge_base(session: AsyncSession) -> int:
    result = await session.execute(select(func.count()).select_from(KnowledgeBase))
    return int(result.scalar_one())


async def insert_knowledge_cases(session: AsyncSession, cases: Sequence[dict[str, Any]], replace: bool = False) -> int:
    if replace:
        await session.execute(delete(KnowledgeBase))
    existing = {row for row in (await session.execute(select(KnowledgeBase.case_id))).scalars()}
    added = 0
    for case in cases:
        if case["case_id"] in existing:
            continue
        payload = {"id": new_id("kb"), **case}
        session.add(KnowledgeBase(**payload))
        added += 1
    await session.commit()
    return added


async def fetch_knowledge_cases(session: AsyncSession, limit: int = 5000) -> Sequence[KnowledgeBase]:
    result = await session.execute(select(KnowledgeBase).limit(limit))
    return result.scalars().all()


async def clear_knowledge_base(session: AsyncSession) -> None:
    await session.execute(delete(KnowledgeBase))
    await session.commit()


async def upsert_glossary(session: AsyncSession, entries: Sequence[dict[str, Any]]) -> int:
    existing = {row for row in (await session.execute(select(Glossary.term))).scalars()}
    added = 0
    for entry in entries:
        if entry["term"] in existing:
            continue
        session.add(Glossary(id=new_id("glo"), **entry))
        added += 1
    await session.commit()
    return added


async def count_glossary(session: AsyncSession) -> int:
    result = await session.execute(select(func.count()).select_from(Glossary))
    return int(result.scalar_one())


async def search_glossary(session: AsyncSession, query: str = "", limit: int = 50) -> Sequence[Glossary]:
    stmt = select(Glossary).order_by(Glossary.term).limit(limit)
    if query:
        pattern = f"%{query.lower()}%"
        stmt = stmt.where(func.lower(Glossary.term).like(pattern) | func.lower(Glossary.definition).like(pattern))
    result = await session.execute(stmt)
    return result.scalars().all()


# ── Кэш ───────────────────────────────────────────────────────────────────────
async def cache_get(session: AsyncSession, key: str) -> Optional[Any]:
    entry = await session.get(CacheEntry, key)
    if entry is None:
        return None
    entry.hits += 1
    await session.commit()
    return entry.output_json


async def cache_set(session: AsyncSession, key: str, value: Any) -> None:
    entry = await session.get(CacheEntry, key)
    if entry is None:
        session.add(CacheEntry(key=key, output_json=value, hits=0))
    else:
        entry.output_json = value
        entry.updated_at = utcnow()
    await session.commit()


async def cache_clear(session: AsyncSession) -> int:
    result = await session.execute(delete(CacheEntry))
    await session.commit()
    return int(result.rowcount or 0)


async def cache_stats(session: AsyncSession) -> dict[str, Any]:
    result = await session.execute(
        select(func.count(), func.coalesce(func.sum(CacheEntry.hits), 0)).select_from(CacheEntry)
    )
    count, hits = result.one()
    return {"entries": int(count), "hits": int(hits)}


# ── Оценка качества ───────────────────────────────────────────────────────────
async def add_evaluation_result(
    session: AsyncSession,
    *,
    run_id: str,
    mode: str,
    model_name: str,
    sample_size: int,
    data_fraction: float,
    horizon: int,
    metrics: dict[str, Any],
    agent_metrics: Optional[dict[str, Any]] = None,
) -> EvaluationResult:
    row = EvaluationResult(
        id=new_id("eval"),
        run_id=run_id,
        mode=mode,
        model_name=model_name,
        sample_size=sample_size,
        data_fraction=data_fraction,
        horizon=horizon,
        metrics_json=metrics,
        agent_metrics_json=agent_metrics or {},
    )
    session.add(row)
    await session.commit()
    return row


async def list_evaluation_results(session: AsyncSession, run_id: Optional[str] = None, limit: int = 500) -> Sequence[EvaluationResult]:
    stmt = select(EvaluationResult).order_by(EvaluationResult.created_at.desc()).limit(limit)
    if run_id:
        stmt = stmt.where(EvaluationResult.run_id == run_id)
    result = await session.execute(stmt)
    return result.scalars().all()


async def add_model_comparison(
    session: AsyncSession,
    *,
    run_id: str,
    models: Sequence[str],
    sample_size: int,
    results: dict[str, Any],
    winner: Optional[str],
) -> ModelComparison:
    row = ModelComparison(
        id=new_id("cmp"),
        run_id=run_id,
        models_json=list(models),
        sample_size=sample_size,
        results_json=results,
        winner=winner,
    )
    session.add(row)
    await session.commit()
    return row


# ── HITL ──────────────────────────────────────────────────────────────────────
async def create_hitl_request(
    session: AsyncSession,
    *,
    task_id: str,
    reason: str,
    options: dict[str, Any],
) -> HITLRequest:
    existing = await session.execute(
        select(HITLRequest).where(
            HITLRequest.task_id == task_id, HITLRequest.status == "pending"
        )
    )
    row = existing.scalar_one_or_none()
    if row is None:
        row = HITLRequest(
            id=new_id("hitl"),
            task_id=task_id,
            reason=reason,
            options_json=options,
            status="pending",
        )
        session.add(row)
    else:
        row.reason = reason
        row.options_json = options
    await session.commit()
    await session.refresh(row)
    return row


async def get_pending_hitl(session: AsyncSession, task_id: str) -> Optional[HITLRequest]:
    result = await session.execute(
        select(HITLRequest)
        .where(HITLRequest.task_id == task_id, HITLRequest.status == "pending")
        .order_by(HITLRequest.created_at.desc())
    )
    return result.scalars().first()


async def list_hitl_requests(session: AsyncSession, status: Optional[str] = "pending", limit: int = 50) -> Sequence[HITLRequest]:
    stmt = select(HITLRequest).order_by(HITLRequest.created_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(HITLRequest.status == status)
    result = await session.execute(stmt)
    return result.scalars().all()


async def resolve_hitl_request(
    session: AsyncSession, task_id: str, resolution: dict[str, Any]
) -> Optional[HITLRequest]:
    row = await get_pending_hitl(session, task_id)
    if row is None:
        return None
    row.status = "resolved"
    row.resolution_json = resolution
    row.resolved_at = datetime.now(timezone.utc)
    await session.commit()
    await session.refresh(row)
    return row


# ── Active learning / обратная связь ─────────────────────────────────────────
async def add_active_learning_items(
    session: AsyncSession, task_id: str, items: Sequence[dict[str, Any]]
) -> int:
    existing = {
        int(row)
        for row in (
            await session.execute(
                select(ActiveLearningItem.row_index).where(ActiveLearningItem.task_id == task_id)
            )
        ).scalars()
    }
    added = 0
    for item in items:
        row_index = int(item.get("row_index", -1))
        if row_index in existing:
            continue
        session.add(
            ActiveLearningItem(
                id=new_id("al"),
                task_id=task_id,
                row_index=row_index,
                features_json=item.get("features", {}),
                predicted_label=item.get("predicted_label"),
                probability=item.get("probability"),
                uncertainty=float(item.get("uncertainty", 0.0)),
                status="pending",
            )
        )
        existing.add(row_index)
        added += 1
    await session.commit()
    return added


async def list_active_learning_items(
    session: AsyncSession, status: Optional[str] = "pending", limit: int = 50
) -> Sequence[ActiveLearningItem]:
    stmt = select(ActiveLearningItem).order_by(ActiveLearningItem.uncertainty.desc()).limit(limit)
    if status:
        stmt = stmt.where(ActiveLearningItem.status == status)
    return (await session.execute(stmt)).scalars().all()


async def resolve_active_learning_item(
    session: AsyncSession,
    item_id: str,
    *,
    status: str,
    corrected_label: Optional[str],
    reviewer: Optional[str],
    comment: str = "",
    user_id: Optional[str] = None,
) -> Optional[ActiveLearningItem]:
    """Атомарно переводит элемент из pending в confirmed/rejected и пишет feedback."""
    if status not in {"confirmed", "rejected"}:
        raise ValueError("Недопустимый статус элемента active learning")
    result = await session.execute(
        select(ActiveLearningItem).where(
            ActiveLearningItem.id == item_id, ActiveLearningItem.status == "pending"
        )
    )
    item = result.scalar_one_or_none()
    if item is None:
        return None
    update_result = await session.execute(
        update(ActiveLearningItem)
        .where(ActiveLearningItem.id == item_id, ActiveLearningItem.status == "pending")
        .values(
            status=status,
            corrected_label=corrected_label,
            reviewer=reviewer,
            resolved_at=utcnow(),
        )
    )
    if update_result.rowcount != 1:
        await session.rollback()
        return None
    if status == "confirmed":
        session.add(
            FeedbackEntry(
                id=new_id("fb"),
                task_id=item.task_id,
                item_id=item.id,
                predicted_label=item.predicted_label,
                corrected_label=corrected_label,
                comment=comment,
                user_id=user_id,
            )
        )
    await session.commit()
    await session.refresh(item)
    return item


async def active_learning_stats(session: AsyncSession) -> dict[str, int]:
    result = await session.execute(
        select(ActiveLearningItem.status, func.count()).group_by(ActiveLearningItem.status)
    )
    return {str(status): int(count) for status, count in result.all()}


async def list_feedback(session: AsyncSession, limit: int = 100) -> Sequence[FeedbackEntry]:
    result = await session.execute(
        select(FeedbackEntry).order_by(FeedbackEntry.created_at.desc()).limit(limit)
    )
    return result.scalars().all()


async def mark_feedback_applied(session: AsyncSession, feedback_id: str) -> None:
    await session.execute(
        update(FeedbackEntry).where(FeedbackEntry.id == feedback_id).values(applied_to_kb=True)
    )
    await session.commit()
