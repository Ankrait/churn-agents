"""Реестр фоновых заданий (оценка, пакетный прогноз) в памяти процесса."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Optional

from backend.utils.ids import new_id
from backend.utils.logging import get_logger

logger = get_logger(__name__)

MAX_JOBS = 100


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    def create(self, kind: str, meta: Optional[dict[str, Any]] = None) -> str:
        job_id = new_id("job")
        self._jobs[job_id] = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "meta": meta or {},
            "progress": [],
            "result": None,
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
        }
        self._trim()
        return job_id

    def update(self, job_id: str, **values: Any) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            return
        job.update(values)
        job["updated_at"] = _now()

    def append_progress(self, job_id: str, entry: dict[str, Any]) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            return
        job["progress"].append(entry)
        job["updated_at"] = _now()

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        return self._jobs.get(job_id)

    def list(self, kind: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        jobs = [
            job for job in self._jobs.values() if kind is None or job["kind"] == kind
        ]
        jobs.sort(key=lambda job: job["created_at"], reverse=True)
        return jobs[:limit]

    def spawn(self, job_id: str, coro_factory: Callable[[], Coroutine[Any, Any, Any]]) -> None:
        async def runner() -> None:
            self.update(job_id, status="running")
            try:
                result = await coro_factory()
                self.update(job_id, status="completed", result=result)
            except Exception as exc:  # noqa: BLE001 — статус фиксируется в реестре
                logger.exception("background_job_failed job=%s", job_id)
                self.update(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")

        task = asyncio.create_task(runner())
        self._tasks[job_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job_id, None))

    def _trim(self) -> None:
        if len(self._jobs) <= MAX_JOBS:
            return
        finished = [
            job_id
            for job_id, job in self._jobs.items()
            if job["status"] in {"completed", "failed"}
        ]
        for job_id in finished[: max(0, len(self._jobs) - MAX_JOBS)]:
            self._jobs.pop(job_id, None)


jobs = JobRegistry()
