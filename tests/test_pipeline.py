"""Интеграционные тесты агентного пайплайна, кэша и HITL."""
from __future__ import annotations


import pytest

from backend.db import repositories as repo
from backend.hitl.active_learning import active_learning
from backend.services.pipeline import (
    PipelineError,
    PipelineParams,
    apply_eval_mode,
    cache_key,
    resolve_dataset_path,
    pipeline_service,
)
from backend.core.models import ForecastState


def test_resolve_dataset_path_guard(tmp_path, small_dataset) -> None:
    with pytest.raises(PipelineError):
        resolve_dataset_path(str(tmp_path / "outside.csv"))
    resolved = resolve_dataset_path(str(small_dataset))
    assert resolved.exists()
    with pytest.raises(PipelineError):
        resolve_dataset_path(str(small_dataset.parent / "missing.csv"))


def test_resolve_dataset_path_relative_to_data(small_dataset) -> None:
    """Путь из /datasets (samples/...) разрешается от data/, а не от корня проекта."""
    resolved = resolve_dataset_path("samples/churn_small.csv")
    assert resolved == small_dataset.resolve()


async def test_pipeline_baseline_and_cache(session, small_dataset) -> None:
    params = PipelineParams(
        dataset_path=str(small_dataset),
        target_column="churn",
        eval_mode="baseline",
        allow_hitl=False,
        title="Тестовый baseline",
    )
    state, cached = await pipeline_service.run(session, params)
    assert cached is False
    assert state.status == "completed"
    assert state.model_type
    assert state.metrics and "f1" in state.metrics
    assert state.reasoning_log
    assert state.final_report["selected_model"] == state.model_type
    assert state.final_report["supervisor"]["stopped_reason"]

    cached_state, cached_flag = await pipeline_service.run(session, params)
    assert cached_flag is True
    assert cached_state.task_id != state.task_id
    assert cached_state.status == "completed"
    assert cached_state.final_report["cached"] is True

    key = cache_key(params, resolve_dataset_path(str(small_dataset)))
    assert await repo.cache_get(session, key) is not None


async def test_pipeline_full_mode_with_rag(session, small_dataset) -> None:
    params = PipelineParams(
        dataset_path=str(small_dataset),
        target_column="churn",
        eval_mode="full",
        allow_hitl=False,
        title="Полный режим",
    )
    state, cached = await pipeline_service.run(session, params, force=True)
    assert cached is False
    assert state.status == "completed"
    assert state.use_kb and state.use_critic and state.use_editor
    assert len(state.rag_context) > 0
    assert state.critic_score is not None
    assert state.critic_failed is False
    task = await repo.get_task(session, state.task_id)
    assert task is not None and task.status == "completed"
    assert task.result_json["eval_mode"] == "full"


async def test_active_learning_and_hitl_resume(session, small_dataset) -> None:
    params = PipelineParams(
        dataset_path=str(small_dataset),
        target_column="churn",
        eval_mode="baseline",
        allow_hitl=False,
        title="Active learning",
    )
    state, _ = await pipeline_service.run(session, params)
    task = await repo.get_task(session, state.task_id)
    assert task is not None
    added = await active_learning.populate_from_task(session, task, limit=5)
    assert added >= 0
    pending = await active_learning.pending(session, limit=10)
    assert isinstance(pending, list)
    stats = await active_learning.stats(session)
    assert "pending" in stats or stats == {}

    await repo.create_hitl_request(
        session,
        task_id=state.task_id,
        reason="тестовый запрос",
        options={"actions": ["accept"]},
    )
    resumed = await pipeline_service.resume(
        session, state.task_id, {"action": "accept", "comment": "ок"}
    )
    assert resumed.status == "completed"
    assert resumed.hitl_resolution == {"action": "accept", "comment": "ок"}
    with pytest.raises(PipelineError):
        await pipeline_service.resume(session, state.task_id, {"action": "accept"})


async def test_pipeline_validation(session, small_dataset) -> None:
    with pytest.raises(PipelineError):
        await pipeline_service.run(
            session,
            PipelineParams(dataset_path=str(small_dataset), eval_mode="unknown"),
        )
    with pytest.raises(PipelineError):
        await pipeline_service.run(
            session,
            PipelineParams(dataset_path=str(small_dataset), eval_mode="baseline", threshold=1.5),
        )


def test_apply_eval_mode() -> None:
    state = ForecastState(task_id="t", series_id="s")
    config = apply_eval_mode(state, "agents_only")
    assert config["use_critic"] is True
    assert state.use_kb is False
    assert state.retrieval_mode == "none"
    with pytest.raises(PipelineError):
        apply_eval_mode(state, "nope")


async def test_get_task_state_missing(session) -> None:
    assert await pipeline_service.get_task_state(session, "task_missing") is None
