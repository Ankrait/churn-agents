"""Celery-задачи и постоянный event loop воркера."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from backend.core.config import get_settings
from backend.db import repositories as repo
from backend.tabular.preprocessing import prepare_tabular
from backend.tabular.training import fit_and_evaluate
from backend.worker.async_runner import get_loop, run_async
from backend.worker.celery_app import celery_app
from backend.worker import tasks as worker_tasks


def test_async_runner_reuses_loop() -> None:
    async def value() -> int:
        return 7

    loop = get_loop()
    result = run_async(value())
    assert result == 7
    assert get_loop() is loop


def test_celery_registration() -> None:
    registered = set(celery_app.tasks)
    for name in (
        "backend.worker.tasks.run_forecast",
        "backend.worker.tasks.batch_predict",
        "backend.worker.tasks.run_eval",
        "backend.worker.tasks.index_knowledge_base",
        "backend.worker.tasks.clear_cache",
        "backend.worker.tasks.import_glossary",
        "backend.worker.tasks.cleanup_old_predictions",
    ):
        assert name in registered


def test_clear_cache_task() -> None:
    from backend.db.session import get_session_factory, init_db

    async def seed() -> None:
        await init_db()
        async with get_session_factory()() as session:
            await repo.cache_set(session, "worker:test", {"value": 1})
            assert await repo.cache_get(session, "worker:test") is not None

    run_async(seed())
    result = worker_tasks.clear_cache()
    assert result["removed"] >= 1


def test_cleanup_old_predictions_removes_stale_files() -> None:
    settings = get_settings()
    directory = Path(settings.predictions_dir)
    directory.mkdir(parents=True, exist_ok=True)
    old_file = directory / "old_worker_test.csv"
    fresh_file = directory / "fresh_worker_test.csv"
    old_file.write_text("x", encoding="utf-8")
    fresh_file.write_text("x", encoding="utf-8")
    stale = time.time() - 40 * 86400
    os.utime(old_file, (stale, stale))

    result = worker_tasks.cleanup_old_predictions(days=30)
    assert result["removed"] >= 1
    assert not old_file.exists()
    assert fresh_file.exists()
    fresh_file.unlink(missing_ok=True)


def test_batch_predict_task(small_dataset) -> None:
    dataset = prepare_tabular(str(small_dataset), target_column="churn")
    fit = fit_and_evaluate(dataset, "fit_logistic_regression")
    assert fit.model_path
    frame = pd.read_csv(small_dataset).drop(columns=["churn"]).head(4)
    result = worker_tasks.batch_predict(fit.model_path, records=frame.to_dict(orient="records"))
    assert result["count"] == 4
    assert result["elapsed_seconds"] >= 0
    with pytest.raises(ValueError):
        worker_tasks.batch_predict(fit.model_path)


async def test_run_forecast_skips_completed_task(session, small_dataset, client) -> None:
    from backend.services.pipeline import PipelineParams, pipeline_service

    state, _ = await pipeline_service.run(
        session,
        PipelineParams(
            dataset_path=str(small_dataset),
            target_column="churn",
            eval_mode="baseline",
            allow_hitl=False,
            allow_active_learning=False,
            title="Воркер: completed",
        ),
        force=True,
    )
    result = await worker_tasks._forecast(state.task_id)
    assert result["skipped"] is True
    assert result["status"] == "completed"


def test_run_forecast_missing_task_raises() -> None:
    with pytest.raises(ValueError):
        worker_tasks.run_forecast("task_does_not_exist")
