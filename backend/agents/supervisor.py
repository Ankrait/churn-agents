"""Supervisor: адаптивный бюджет, rollback, HITL и reasoning_log."""
from __future__ import annotations

import copy
import time
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.base import ReasoningTracer
from backend.agents.critic import Critic
from backend.agents.data_analyst import DataAnalyst
from backend.agents.editor import Editor
from backend.agents.model_selector import ModelSelector
from backend.agents.validator import Validator
from backend.core.constants import (
    ADAPTIVE_BUDGET_LOW,
    ADAPTIVE_BUDGET_MID,
    CRITIC_PASS_THRESHOLD,
    HITL_ACTIONS,
    MAX_PIPELINE_ITERATIONS,
)
from backend.core.llm.manager import LLMManager, get_llm_manager
from backend.core.llm.tools import tool_registry
from backend.core.models import ForecastState
from backend.db import repositories as repo
from backend.utils.ids import new_id, utcnow
from backend.utils.logging import get_logger

logger = get_logger(__name__)

_EPHEMERAL_KEYS = (
    "critic_score",
    "critic_quality",
    "critic_robustness",
    "critic_interpretability",
    "critic_reasoning",
    "critic_suggestions",
    "critic_action",
    "critic_passed",
    "critic_failed",
    "validation_passed",
    "validation_issues",
    "editor_changed",
    "editor_failed",
    "editor_rolled_back",
    "editor_original_params",
    "editor_iterations",
)


class Supervisor:
    def __init__(self, llm: Optional[LLMManager] = None):
        self.llm = llm or get_llm_manager()
        self.tracer: Optional[ReasoningTracer] = None
        self.data_analyst: Optional[DataAnalyst] = None
        self.model_selector: Optional[ModelSelector] = None
        self.validator: Optional[Validator] = None
        self.critic: Optional[Critic] = None
        self.editor: Optional[Editor] = None

    def _setup(self, session: AsyncSession, request_id: str) -> None:
        self.tracer = ReasoningTracer(session, request_id)
        self.data_analyst = DataAnalyst(self.tracer, self.llm)
        self.model_selector = ModelSelector(self.tracer, self.llm)
        self.validator = Validator(self.tracer, self.llm)
        self.critic = Critic(self.tracer, self.llm)
        self.editor = Editor(self.tracer, self.llm)

    # ── Публичный запуск ──────────────────────────────────────────────────────
    async def run(
        self, state: ForecastState, session: AsyncSession, request_id: Optional[str] = None
    ) -> ForecastState:
        self._setup(session, request_id or state.task_id)
        root_id = new_id("span")
        state.log_id = root_id
        state.status = "running"
        state.error = None
        self._reset_run_fields(state)
        started_at = utcnow()
        started_perf = time.perf_counter()
        await self._persist(state, session, "running")
        try:
            assert self.data_analyst
            state = await self.data_analyst.run(
                state,
                session,
                parent_id=root_id,
                input_summary=f"dataset={state.dataset_path}, task_type={state.task_type}",
            )
            await self._persist(state, session, "running")
            await self._run_pipeline(state, session, root_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("supervisor_failed")
            state.status = "failed"
            state.error = f"{type(exc).__name__}: {exc}"
            state.stopped_reason = "error"
            await repo.update_task(
                session,
                state.task_id,
                status="failed",
                state=state.model_dump(),
                error=state.error,
            )
            if self.tracer:
                await self.tracer.log(
                    span_id=root_id,
                    parent_id=None,
                    agent_name="supervisor",
                    step="pipeline.failed",
                    input_summary=f"task={state.task_id}",
                    output_summary=state.error,
                    status="error",
                    latency_ms=(time.perf_counter() - started_perf) * 1000,
                    started_at=started_at,
                )
            raise
        return state

    def _reset_run_fields(self, state: ForecastState) -> None:
        for key in _EPHEMERAL_KEYS:
            field = ForecastState.model_fields.get(key)
            if field is None:
                continue
            default = field.get_default(call_default_factory=True)
            setattr(state, key, copy.deepcopy(default))
        state.iteration = 0
        state.iterations = 0
        state.budget = 0
        state.initial_score = None
        state.final_score = None
        state.stopped_reason = None
        state.reasoning_log = []
        state.best_result = None
        state.editor_rolled_back = False
        state.metadata.pop("editor_param_overrides", None)
        state.metadata.pop("editor_notes", None)
        state.metadata.pop("preferred_model", None)
        state.metadata.pop("critic_fallback", None)

    async def _run_pipeline(
        self, state: ForecastState, session: AsyncSession, root_id: str
    ) -> None:
        assert self.model_selector and self.validator and self.critic and self.editor

        # 1. Первичный выбор модели и формальная проверка.
        state.iteration = 0
        state = await self.model_selector.run(
            state, session, parent_id=root_id, input_summary="первичный выбор модели"
        )
        await self._persist(state, session, "running")
        state = await self.validator.run(state, session, parent_id=root_id)
        if state.use_critic:
            state = await self.critic.run(state, session, parent_id=root_id)
        state.initial_score = state.critic_score
        self._remember_best(state)

        if state.critic_failed:
            state.stopped_reason = "critic_failed"
            await self._finish_or_hitl(state, session, root_id)
            return
        if not state.use_critic and not state.use_editor:
            state.stopped_reason = "agents_disabled"
            await self._finish_or_hitl(state, session, root_id)
            return
        if self._compute_final(state):
            state.stopped_reason = "converged"
            await self._finish_or_hitl(state, session, root_id)
            return
        if not state.use_editor:
            state.stopped_reason = "max_iterations"
            await self._finish_or_hitl(state, session, root_id)
            return

        budget = self._adaptive_budget(state)
        state.budget = budget
        if budget <= 0:
            state.stopped_reason = "converged"
            await self._finish_or_hitl(state, session, root_id)
            return

        # 2. Цикл Editor -> ModelSelector -> Validator -> Critic с rollback.
        for _ in range(budget):
            snapshot = self._snapshot(state)
            previous_quality = self._quality(state)
            previous_valid = state.validation_passed

            state = await self.editor.run(
                state,
                session,
                parent_id=root_id,
                input_summary=f"issues={state.validation_issues}, critic={state.critic_score}",
            )
            await self._persist(state, session, "running")
            if not state.editor_changed:
                state.stopped_reason = "no_change"
                break
            state.iteration += 1
            state.iterations += 1
            state = await self.model_selector.run(
                state,
                session,
                parent_id=root_id,
                input_summary=f"итерация {state.iteration + 1}",
            )
            await self._persist(state, session, "running")
            state = await self.validator.run(state, session, parent_id=root_id)
            if state.use_critic:
                state = await self.critic.run(state, session, parent_id=root_id)
            if state.critic_failed:
                state.stopped_reason = "critic_failed"
                break
            if not self._is_improvement(previous_quality, previous_valid, state):
                self._restore(state, snapshot)
                state.editor_rolled_back = True
                state.stopped_reason = "rollback_regression"
                break
            self._remember_best(state)
            await self._persist(state, session, "running")
            if self._compute_final(state):
                state.stopped_reason = "converged"
                break
        else:
            state.stopped_reason = "max_iterations"

        await self._finish_or_hitl(state, session, root_id)

    # ── Адаптивный бюджет ─────────────────────────────────────────────────────
    def _adaptive_budget(self, state: ForecastState) -> int:
        score = state.critic_score
        if score is None or score < ADAPTIVE_BUDGET_LOW:
            return min(MAX_PIPELINE_ITERATIONS, 3)
        if score < ADAPTIVE_BUDGET_MID:
            return min(MAX_PIPELINE_ITERATIONS, 2)
        actionable = bool(state.critic_suggestions) or not state.validation_passed
        return 1 if actionable else 0

    def _is_improvement(
        self, previous_quality: float, previous_valid: bool, state: ForecastState
    ) -> bool:
        if state.critic_failed:
            return False
        if previous_valid and not state.validation_passed:
            return False
        return self._quality(state) > previous_quality

    def _quality(self, state: ForecastState) -> float:
        metrics = state.metrics or {}
        if state.problem_type == "regression" or state.task_type == "timeseries":
            mae = metrics.get("mae")
            base = -(float(mae) if mae is not None else 1e6) / 100.0
        else:
            f1 = float(metrics.get("f1") or 0.0)
            roc_auc = float(metrics.get("roc_auc") or f1)
            base = 10.0 * (0.7 * f1 + 0.3 * roc_auc)
        base += float(state.critic_score or 0.0)
        if not state.validation_passed:
            base -= 2.5
        return round(base, 6)

    def _compute_final(self, state: ForecastState) -> bool:
        if state.critic_failed:
            return False
        if not state.validation_passed:
            return False
        return state.critic_score is None or float(state.critic_score) >= CRITIC_PASS_THRESHOLD

    # ── Snapshot / restore ────────────────────────────────────────────────────
    _SNAPSHOT_FIELDS = (
        "model_type",
        "model_params",
        "model_path",
        "predictions_path",
        "metrics",
        "feature_importance",
        "threshold",
        "diagnostics",
        "validation_passed",
        "validation_issues",
        "critic_score",
        "critic_quality",
        "critic_robustness",
        "critic_interpretability",
        "critic_reasoning",
        "critic_suggestions",
        "critic_action",
        "critic_passed",
        "critic_failed",
        "metadata",
        "rag_context",
        "selector_reasoning",
        "editor_changed",
        "editor_failed",
        "editor_original_params",
        "editor_iterations",
    )

    def _snapshot(self, state: ForecastState) -> dict[str, Any]:
        return {field: copy.deepcopy(getattr(state, field)) for field in self._SNAPSHOT_FIELDS}

    def _restore(self, state: ForecastState, snapshot: dict[str, Any]) -> None:
        reasoning_log = state.reasoning_log
        for field, value in snapshot.items():
            setattr(state, field, copy.deepcopy(value))
        state.reasoning_log = reasoning_log

    def _remember_best(self, state: ForecastState) -> None:
        quality = self._quality(state)
        current = float((state.best_result or {}).get("quality", float("-inf")))
        if quality > current:
            snapshot = self._snapshot(state)
            snapshot["quality"] = quality
            snapshot["iteration"] = state.iteration
            state.best_result = snapshot

    def _restore_best(self, state: ForecastState) -> None:
        best = state.best_result
        if best:
            self._restore(state, best)

    # ── Завершение / HITL ─────────────────────────────────────────────────────
    async def _finish_or_hitl(
        self, state: ForecastState, session: AsyncSession, root_id: str
    ) -> None:
        final_ok = self._compute_final(state)
        if final_ok:
            state.stopped_reason = state.stopped_reason or "converged"
            self._restore_best(state)
            state.best_result = None
            await self._finalize(state, session, root_id, converged=True)
            return
        if state.critic_failed:
            # Инфраструктурная ошибка Critic: HITL не создаём, оценка недостоверна.
            self._restore_best(state)
            state.best_result = None
            await self._finalize(state, session, root_id, converged=False)
            return
        if state.allow_hitl and not state.hitl_resolution:
            await self._request_hitl(state, session, root_id)
            return
        self._restore_best(state)
        state.best_result = None
        await self._finalize(state, session, root_id, converged=False)

    async def _request_hitl(self, state: ForecastState, session: AsyncSession, root_id: str) -> None:
        assert self.tracer
        models = [tool.name for tool in tool_registry.available(state.task_type, state.problem_type)]
        reason = (
            f"Качество не достигло порога: validation_passed={state.validation_passed}, "
            f"critic_score={state.critic_score}/10, stopped_reason={state.stopped_reason}. "
            "Требуется решение пользователя."
        )
        options = {
            "actions": list(HITL_ACTIONS),
            "models": models,
            "current_model": state.model_type,
            "threshold": state.threshold,
            "metrics": state.metrics,
            "validation_passed": state.validation_passed,
            "validation_issues": state.validation_issues,
            "critic_score": state.critic_score,
            "critic_reasoning": state.critic_reasoning,
            "editor_notes": state.metadata.get("editor_notes", []),
            "stopped_reason": state.stopped_reason,
        }
        await repo.create_hitl_request(session, task_id=state.task_id, reason=reason, options=options)
        state.hitl_requested = True
        state.hitl_reason = reason
        state.status = "waiting_for_human"
        state.final_score = state.critic_score
        state.reasoning_log.append(
            {
                "agent": "supervisor",
                "step": "pipeline.waiting_for_human",
                "reason": reason,
                "options": {"actions": options["actions"], "models": models},
            }
        )
        await self._persist(state, session, "waiting_for_human")
        await self.tracer.log(
            span_id=root_id,
            parent_id=None,
            agent_name="supervisor",
            step="pipeline.waiting_for_human",
            input_summary=f"task={state.task_id}",
            output_summary=reason,
            status="hitl",
            parameters={"stopped_reason": state.stopped_reason, "budget": state.budget},
        )

    async def _finalize(
        self, state: ForecastState, session: AsyncSession, root_id: str, converged: bool
    ) -> None:
        state.status = "completed"
        state.hitl_requested = False
        state.final_score = state.critic_score
        report = self._build_report(state, converged)
        state.final_report = report
        state.reasoning_log.append(
            {
                "agent": "supervisor",
                "step": "pipeline.completed",
                "iterations": state.iterations,
                "stopped_reason": state.stopped_reason,
                "budget": state.budget,
                "initial_score": state.initial_score,
                "final_score": state.final_score,
                "converged": converged,
            }
        )
        await repo.update_task(
            session,
            state.task_id,
            status="completed",
            state=state.model_dump(),
            result=report,
            problem_type=state.problem_type,
        )
        if self.tracer:
            await self.tracer.log(
                span_id=root_id,
                parent_id=None,
                agent_name="supervisor",
                step="pipeline.completed",
                input_summary=f"task={state.task_id}",
                output_summary=(
                    f"model={state.model_type}; stopped_reason={state.stopped_reason}; "
                    f"iterations={state.iterations}; converged={converged}"
                ),
                status="ok",
                tokens=state.llm_tokens,
                parameters={
                    "budget": state.budget,
                    "initial_score": state.initial_score,
                    "final_score": state.final_score,
                },
            )

    def _build_report(self, state: ForecastState, converged: bool) -> dict[str, Any]:
        return {
            "task_id": state.task_id,
            "task_type": state.task_type,
            "problem_type": state.problem_type,
            "eval_mode": state.eval_mode,
            "target_column": state.target_column,
            "selected_model": state.model_type,
            "model_params": state.model_params,
            "threshold": state.threshold,
            "metrics": state.metrics,
            "validation": {"passed": state.validation_passed, "issues": state.validation_issues},
            "critic": {
                "score": state.critic_score,
                "quality": state.critic_quality,
                "robustness": state.critic_robustness,
                "interpretability": state.critic_interpretability,
                "reasoning": state.critic_reasoning,
                "suggestions": state.critic_suggestions,
                "failed": state.critic_failed,
            },
            "supervisor": {
                "iterations": state.iterations,
                "budget": state.budget,
                "initial_score": state.initial_score,
                "final_score": state.final_score,
                "stopped_reason": state.stopped_reason,
                "converged": converged,
                "editor_rolled_back": state.editor_rolled_back,
                "use_critic": state.use_critic,
                "use_editor": state.use_editor,
            },
            "rag_cases": state.rag_context,
            "feature_importance": state.feature_importance,
            "predictions_path": state.predictions_path,
            "model_path": state.model_path,
            "dataset_summary": (state.metadata or {}).get("summary"),
            "llm": {
                "provider": state.llm_provider,
                "tokens": state.llm_tokens,
                "fallback": bool((state.metadata or {}).get("selector_fallback")),
            },
            "hitl": state.hitl_resolution,
            "editor_notes": (state.metadata or {}).get("editor_notes", []),
            "diagnostics": state.diagnostics,
            "reasoning_log": state.reasoning_log,
        }

    # ── HITL resume ───────────────────────────────────────────────────────────
    async def resume(
        self, state: ForecastState, session: AsyncSession, resolution: dict[str, Any]
    ) -> ForecastState:
        self._setup(session, state.task_id)
        assert self.editor and self.data_analyst
        state.hitl_resolution = resolution
        state.hitl_requested = False
        state.allow_hitl = False
        state.editor_rolled_back = False
        root_id = new_id("span")
        state.log_id = root_id
        state.status = "running"
        await self._persist(state, session, "running")
        try:
            action = str(resolution.get("action", "accept"))
            if action == "accept":
                self._restore_best(state)
                state.best_result = None
                state.stopped_reason = "hitl_accept"
                await self._finalize(state, session, root_id, converged=state.validation_passed)
                return state
            state.iteration += 1
            state.iterations += 1
            state = await self.editor.run(
                state, session, parent_id=root_id, input_summary=f"HITL: {resolution}"
            )
            state = await self.model_selector.run(
                state, session, parent_id=root_id, input_summary="HITL: повторное обучение"
            )
            state = await self.validator.run(state, session, parent_id=root_id)
            if state.use_critic:
                state = await self.critic.run(state, session, parent_id=root_id)
            self._remember_best(state)
            state.stopped_reason = "hitl_resolved" if self._compute_final(state) else "max_iterations"
            await self._finish_or_hitl(state, session, root_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("supervisor_resume_failed")
            state.status = "failed"
            state.error = f"{type(exc).__name__}: {exc}"
            await repo.update_task(
                session, state.task_id, status="failed", state=state.model_dump(), error=state.error
            )
            raise
        return state

    async def _persist(self, state: ForecastState, session: AsyncSession, status: str) -> None:
        await repo.update_task(
            session,
            state.task_id,
            status=status,
            state=state.model_dump(),
            problem_type=state.problem_type,
        )
