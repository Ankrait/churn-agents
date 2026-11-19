"""Конфигурация Celery: брокер Redis, очереди, beat-расписание."""
from __future__ import annotations

from celery import Celery
from celery.schedules import crontab

from backend.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "mfl",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.worker.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=60 * 30,
    task_soft_time_limit=60 * 25,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=50,
    result_expires=60 * 60 * 24,
    broker_connection_retry_on_startup=True,
    task_default_queue="mfl",
    task_routes={
        "backend.worker.tasks.run_forecast": {"queue": "forecast"},
        "backend.worker.tasks.run_eval": {"queue": "eval"},
        "backend.worker.tasks.batch_predict": {"queue": "forecast"},
        "backend.worker.tasks.index_knowledge_base": {"queue": "maintenance"},
        "backend.worker.tasks.clear_cache": {"queue": "maintenance"},
        "backend.worker.tasks.import_glossary": {"queue": "maintenance"},
        "backend.worker.tasks.cleanup_old_predictions": {"queue": "maintenance"},
    },
    beat_schedule={
        "refresh-kb-index-every-6-hours": {
            "task": "backend.worker.tasks.index_knowledge_base",
            "schedule": crontab(minute=7, hour="*/6"),
            "kwargs": {"rebuild_index": True},
        },
        "clear-cache-nightly": {
            "task": "backend.worker.tasks.clear_cache",
            "schedule": crontab(minute=23, hour=3),
        },
        "cleanup-predictions-weekly": {
            "task": "backend.worker.tasks.cleanup_old_predictions",
            "schedule": crontab(minute=41, hour=4, day_of_week="sun"),
            "kwargs": {"days": 30},
        },
    },
)
