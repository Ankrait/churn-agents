"""Сервис запуска агентного пайплайна: режимы, кэш, задачи, HITL."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.supervisor import Supervisor
from backend.core.config import get_settings
from backend.core.constants import EVAL_MODES, SUPPORTED_EXTENSIONS
from backend.core.models import ForecastState
from backend.db import repositories as repo
from backend.hitl.active_learning import active_learning
from backend.utils.ids import new_id
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class PipelineError(ValueError):
    """Ошибка входных параметров запуска пайплайна."""


@dataclass
class PipelineParams:
    dataset_path: str
    target_column: Optional[str] = None
    task_type: str = "tabular"
    problem_type: Optional[str] = None
    title: str = ""
    eval_mode: str = "full"
    allow_hitl: bool = True
    allow_active_learning: bool = True
    horizon: int = 1
    freq: Optional[str] = None
    threshold: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_dataset_path(raw_path: str) -> Path:
    """Проверяет, что датасет лежит в разрешённом каталоге проекта.

    Относительные пути трактуются от каталога ``data/`` (так их отдаёт
    ``/datasets`` и ожидает форма в Streamlit). Для совместимости путь,
    начинающийся с ``data/`` или существующий только от корня проекта,
    разрешается от корня.
    """
    settings = get_settings()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        data_candidate = (settings.data_path / candidate).resolve()
        base_candidate = (settings.base_dir / candidate).resolve()
        candidate = data_candidate if data_candidate.exists() else base_candidate
    else:
        candidate = candidate.resolve()
    allowed_roots = [
        settings.data_path.resolve(),
        settings.upload_path.resolve(),
        settings.import_dir.resolve(),
        settings.samples_dir.resolve(),
        settings.eval_dir.resolve(),
    ]
    if not any(root == candidate or root in candidate.parents for root in allowed_roots):
        raise PipelineError("Датасет должен находиться в каталоге data/ проекта")
    if not candidate.exists():
        raise PipelineError(f"Файл датасета не найден: {candidate}")
    if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise PipelineError(
            f"Неподдерживаемый формат {candidate.suffix}. Допустимо: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return candidate


def dataset_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(params: PipelineParams, path: Path) -> str:
    payload = {
        "dataset": dataset_digest(path),
        "target": params.target_column,
        "task_type": params.task_type,
        "problem_type": params.problem_type,
        "mode": params.eval_mode,
        "threshold": params.threshold,
        "horizon": params.horizon,
        "freq": params.freq,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return "predict:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def apply_eval_mode(state: ForecastState, mode: str) -> dict[str, Any]:
    if mode not in EVAL_MODES:
        raise PipelineError(
            f"Неизвестный режим оценки '{mode}'. Доступно: {', '.join(EVAL_MODES)}"
        )
    config = EVAL_MODES[mode]
    state.eval_mode = mode
    state.use_kb = bool(config.get("use_kb", True))
    state.retrieval_mode = str(config.get("retrieval", "hybrid"))
    state.use_glossary = bool(config.get("use_glossary", True))
    state.use_critic = bool(config.get("use_critic", True))
    state.use_editor = bool(config.get("use_editor", True))
    return config


class PipelineService:
    async def _build_state(
        self, session: AsyncSession, params: PipelineParams, *, user_id: Optional[str], key: Optional[str]
    ) -> ForecastState:
        path = resolve_dataset_path(params.dataset_path)
        task_id = new_id("task")
        series_id = f"{path.stem}-{new_id('ds')[-6:]}"
        state = ForecastState(
            task_id=task_id,
            series_id=series_id,
            task_type=params.task_type,  # type: ignore[arg-type]
            problem_type=params.problem_type,  # type: ignore[arg-type]
            target_column=params.target_column,
            dataset_path=str(path),
            horizon=params.horizon,
            freq=params.freq,
            threshold=params.threshold,
            allow_hitl=params.allow_hitl,
            metadata={**params.metadata, "cache_key": key},
        )
        apply_eval_mode(state, params.eval_mode)
        await repo.create_forecast_task(
            session,
            task_id=task_id,
            title=params.title or f"Прогноз оттока: {path.name}",
            task_type=params.task_type,
            target_column=params.target_column,
            horizon=params.horizon,
            freq=params.freq,
            dataset_path=str(path),
            user_id=user_id,
            kind="forecast",
            state=state.model_dump(),
        )
        return state

    async def create_task(
        self,
        session: AsyncSession,
        params: PipelineParams,
        *,
        user_id: Optional[str] = None,
        force: bool = False,
    ) -> tuple[ForecastState, bool]:
        """Создаёт задачу в БД. Возвращает состояние и признак кэш-попадания."""
        path = resolve_dataset_path(params.dataset_path)
        if params.eval_mode not in EVAL_MODES:
            raise PipelineError(
                f"Неизвестный режим оценки '{params.eval_mode}'. Доступно: {', '.join(EVAL_MODES)}"
            )
        if not 0.0 < params.threshold < 1.0:
            raise PipelineError("threshold должен быть в интервале (0, 1)")
        settings = get_settings()
        key = cache_key(params, path) if settings.cache_backend == "db" else None
        if key and not force:
            cached = await repo.cache_get(session, key)
            if cached:
                return await self._restore_cached(session, cached, params, user_id), True
        state = await self._build_state(session, params, user_id=user_id, key=key)
        return state, False

    async def execute(
        self,
        session: AsyncSession,
        state: ForecastState,
        *,
        allow_active_learning: bool = True,
    ) -> ForecastState:
        """Выполняет агентный пайплайн для уже созданной задачи."""
        settings = get_settings()
        key = (state.metadata or {}).get("cache_key")
        supervisor = Supervisor()
        state = await supervisor.run(state, session, request_id=state.task_id)

        if state.status == "completed" and key:
            await repo.cache_set(
                session,
                key,
                {"state": state.model_dump(), "report": state.final_report},
            )
        if (
            state.status == "completed"
            and allow_active_learning
            and settings.active_learning_enabled
        ):
            task = await repo.get_task(session, state.task_id)
            if task is not None:
                try:
                    await active_learning.populate_from_task(session, task)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("active_learning_failed: %s", exc)
        return state

    async def run(
        self,
        session: AsyncSession,
        params: PipelineParams,
        *,
        user_id: Optional[str] = None,
        force: bool = False,
    ) -> tuple[ForecastState, bool]:
        """Запускает пайплайн. Возвращает состояние и признак попадания в кэш."""
        state, cached = await self.create_task(
            session, params, user_id=user_id, force=force
        )
        if cached:
            return state, True
        state = await self.execute(
            session, state, allow_active_learning=params.allow_active_learning
        )
        return state, False

    async def _restore_cached(
        self,
        session: AsyncSession,
        cached: dict[str, Any],
        params: PipelineParams,
        user_id: Optional[str],
    ) -> ForecastState:
        state_data = dict(cached.get("state") or {})
        report = dict(cached.get("report") or {})
        task_id = new_id("task")
        state_data["task_id"] = task_id
        state_data.pop("hitl_requested", None)
        state_data["status"] = "completed"
        state = ForecastState(**state_data)
        state.task_id = task_id
        state.status = "completed"
        state.final_report = {**report, "task_id": task_id, "cached": True}
        report["task_id"] = task_id
        await repo.create_forecast_task(
            session,
            task_id=task_id,
            title=params.title or f"Прогноз оттока: {Path(params.dataset_path).name}",
            task_type=params.task_type,
            target_column=params.target_column,
            horizon=params.horizon,
            freq=params.freq,
            dataset_path=str(resolve_dataset_path(params.dataset_path)),
            user_id=user_id,
            kind="forecast",
            state=state.model_dump(),
            status="completed",
        )
        await repo.update_task(
            session,
            task_id,
            status="completed",
            state=state.model_dump(),
            result=state.final_report,
        )
        return state

    async def resume(
        self,
        session: AsyncSession,
        task_id: str,
        resolution: dict[str, Any],
    ) -> ForecastState:
        task = await repo.get_task(session, task_id)
        if task is None:
            raise PipelineError(f"Задача не найдена: {task_id}")
        if not task.state_json:
            raise PipelineError("У задачи отсутствует сохранённое состояние")
        pending = await repo.get_pending_hitl(session, task_id)
        if pending is None:
            raise PipelineError("Для задачи нет ожидающего HITL-запроса")
        action = str(resolution.get("action", "accept"))
        if action not in {"accept", "change_model", "change_threshold", "retry"}:
            raise PipelineError(f"Недопустимое действие HITL: {action}")
        state = ForecastState(**task.state_json)
        state.allow_hitl = False
        await repo.resolve_hitl_request(session, task_id, resolution)
        supervisor = Supervisor()
        state = await supervisor.resume(state, session, resolution)
        return state

    async def get_task_state(self, session: AsyncSession, task_id: str) -> Optional[ForecastState]:
        task = await repo.get_task(session, task_id)
        if task is None or not task.state_json:
            return None
        state = ForecastState(**task.state_json)
        if task.result_json:
            state.final_report = task.result_json
        return state


pipeline_service = PipelineService()
