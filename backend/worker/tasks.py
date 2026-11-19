"""Celery-задачи: прогноз, оценка, индексация, обслуживание."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from celery.signals import worker_process_init

from backend.core.config import get_settings
from backend.core.models import ForecastState
from backend.db import repositories as repo
from backend.db.session import dispose_db, get_session_factory, init_db
from backend.evaluation.runner import EvalConfig, run_evaluation
from backend.retrieval.service import retrieval_service
from backend.services.inference import predict_file, predict_records
from backend.services.pipeline import pipeline_service
from backend.utils.logging import configure_logging, get_logger
from backend.worker.async_runner import run_async
from backend.worker.celery_app import celery_app

logger = get_logger(__name__)


@worker_process_init.connect
def _init_worker(**kwargs: Any) -> None:
    configure_logging()
    logger.info("celery_worker_started")


async def _forecast(task_id: str) -> dict[str, Any]:
    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        task = await repo.get_task(session, task_id)
        if task is None:
            raise ValueError(f"Задача не найдена: {task_id}")
        if not task.state_json:
            raise ValueError(f"У задачи {task_id} нет состояния")
        state = ForecastState(**task.state_json)
        if state.status in {"completed", "waiting_for_human"}:
            return {
                "task_id": task_id,
                "status": state.status,
                "skipped": True,
            }
        state = await pipeline_service.execute(session, state)
        return {
            "task_id": task_id,
            "status": state.status,
            "model_type": state.model_type,
            "critic_score": state.critic_score,
            "stopped_reason": state.stopped_reason,
        }


@celery_app.task(
    name="backend.worker.tasks.run_forecast",
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    max_retries=2,
)
def run_forecast(task_id: str) -> dict[str, Any]:
    return run_async(_forecast(task_id))


@celery_app.task(name="backend.worker.tasks.batch_predict")
def batch_predict(
    model_path: str,
    records: Optional[list[dict[str, Any]]] = None,
    batch_path: Optional[str] = None,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    if records:
        predictions = predict_records(model_path, records, threshold=threshold)
    elif batch_path:
        predictions = predict_file(model_path, batch_path, threshold=threshold)
    else:
        raise ValueError("Передайте records или batch_path")
    return {
        "model_path": model_path,
        "count": len(predictions),
        "predictions": predictions,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


async def _eval(payload: dict[str, Any]) -> dict[str, Any]:
    await init_db()
    config = EvalConfig(
        modes=list(payload.get("modes") or []),
        data_fractions=[float(value) for value in payload.get("data_fractions") or [1.0]],
        repeats=int(payload.get("repeats", 1)),
        seed=int(payload.get("seed", 42)),
        max_rows=payload.get("max_rows"),
        dataset_path=payload.get("dataset_path"),
        target_column=payload.get("target_column"),
    )
    factory = get_session_factory()
    async with factory() as session:
        result = await run_evaluation(config, session)
    return {
        "run_id": result["run_id"],
        "duration_seconds": result["duration_seconds"],
        "artifacts": result.get("artifacts"),
        "summary": {
            mode: {
                "runs": entry.get("runs"),
                "f1_mean": entry.get("f1_mean"),
                "roc_auc_mean": entry.get("roc_auc_mean"),
                "critic_mean": entry.get("critic_mean"),
            }
            for mode, entry in result["summary"].items()
        },
    }


@celery_app.task(name="backend.worker.tasks.run_eval", time_limit=60 * 60)
def run_eval(payload: dict[str, Any]) -> dict[str, Any]:
    return run_async(_eval(payload))


async def _index_knowledge_base(
    rebuild_index: bool = False,
    regenerate: bool = False,
    count: int = 1200,
    replace: bool = False,
) -> dict[str, Any]:
    import importlib

    await init_db()
    module = importlib.import_module("scripts.import.add_kb")
    await module.run(
        SimpleNamespace(
            file="",
            count=count,
            seed=42,
            regenerate=regenerate,
            replace=replace,
        )
    )
    if rebuild_index:
        retrieval_service.invalidate()
    return {"status": "ok", "regenerate": regenerate, "replace": replace}


@celery_app.task(name="backend.worker.tasks.index_knowledge_base", time_limit=60 * 30)
def index_knowledge_base(
    rebuild_index: bool = False,
    regenerate: bool = False,
    count: int = 1200,
    replace: bool = False,
) -> dict[str, Any]:
    return run_async(
        _index_knowledge_base(
            rebuild_index=rebuild_index,
            regenerate=regenerate,
            count=count,
            replace=replace,
        )
    )


async def _clear_cache() -> dict[str, Any]:
    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        removed = await repo.cache_clear(session)
    return {"removed": removed}


@celery_app.task(name="backend.worker.tasks.clear_cache")
def clear_cache() -> dict[str, Any]:
    return run_async(_clear_cache())


async def _import_glossary(reset: bool = False) -> dict[str, Any]:
    import importlib

    await init_db()
    module = importlib.import_module("scripts.import.add_glossary")
    await module.run(reset)
    return {"status": "ok", "reset": reset}


@celery_app.task(name="backend.worker.tasks.import_glossary")
def import_glossary(reset: bool = False) -> dict[str, Any]:
    return run_async(_import_glossary(reset))


@celery_app.task(name="backend.worker.tasks.cleanup_old_predictions")
def cleanup_old_predictions(days: int = 30) -> dict[str, Any]:
    settings = get_settings()
    cutoff = time.time() - days * 86400
    removed = 0
    for path in Path(settings.predictions_dir).glob("*"):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError as exc:  # noqa: BLE001
            logger.warning("cleanup_failed %s: %s", path, exc)
    return {"removed": removed, "days": days}


@celery_app.task(name="backend.worker.tasks.dispose_engine")
def dispose_engine() -> dict[str, Any]:
    run_async(dispose_db())
    return {"status": "disposed"}
