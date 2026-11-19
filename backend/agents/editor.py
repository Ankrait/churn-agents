"""Editor: LLM-редактор гиперпараметров с детерминированным fallback.

Правила:
- не работает при critic_failed;
- не вызывает LLM, если нет ни ошибок, ни предупреждений, ни suggestions;
- «NO-CHANGE — лучше сломанного изменения»: правки применяются только к
  существующим полям выбранного инструмента и только по делу.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.base import Agent
from backend.core.llm.tools import tool_registry
from backend.core.models import ForecastState

SYSTEM_PROMPT = """Ты — Editor мультиагентной системы прогнозирования оттока.
Тебе дают текущую модель, её гиперпараметры, замечания Validator и предложения Critic.
Предложи минимальные изменения: либо другую модель из списка доступных, либо новые
гиперпараметры. Не добавляй новые признаки, субъекты или этапы пайплайна.
Если изменения не нужны — верни {"action": "no_change"}.

Верни СТРОГО JSON:
{"action": "change|no_change", "model_type": "<имя инструмента>",
 "arguments": {"<поле>": <значение>}, "reasoning": "<1 предложение>"}
"""


class Editor(Agent):
    name = "editor"
    temperature = 0.3

    async def process(self, state: ForecastState, session: AsyncSession, span_id: str) -> ForecastState:
        state.editor_iterations = int(state.metadata.get("editor_iterations") or 0) + 1
        state.editor_changed = False
        state.editor_failed = False
        state.editor_original_params = dict(state.model_params or {})
        resolution = state.hitl_resolution or {}
        action = resolution.get("action")

        if state.critic_failed:
            state.metadata["editor_notes"] = ["Skipped: critic_failed"]
            return state

        available = {tool.name for tool in tool_registry.available(state.task_type, state.problem_type)}

        # Явные команды HITL обрабатываются до проверки issues.
        if action == "change_model" and resolution.get("model_type"):
            preferred = str(resolution["model_type"])
            if preferred in available:
                state.metadata["preferred_model"] = preferred
                state.model_params = {}
                state.editor_changed = True
                self._note(state, f"HITL: выбрана модель {preferred}")
                return state
            self._note(state, f"HITL: модель {preferred} недоступна — оставлена текущая")

        if action == "change_threshold" and resolution.get("threshold") is not None:
            threshold = float(resolution["threshold"])
            overrides = self._filter_overrides(state.model_type, {"threshold": threshold})
            state.metadata["editor_param_overrides"] = overrides
            state.editor_changed = bool(overrides)
            self._note(state, f"HITL: порог изменён на {threshold}")
            return state

        issues = list(state.validation_issues) + list(state.critic_suggestions)
        if not issues:
            self._note(state, "No issues to fix")
            return state

        params = dict(state.model_params or {})
        overrides: dict[str, Any] = {}
        notes: list[str] = list(state.metadata.get("editor_notes") or [])
        notes.append("Причина: " + "; ".join(map(str, issues[:4])))

        llm_applied = await self._try_llm_edit(state, available, issues)
        if llm_applied:
            notes.append("Применены правки LLM-редактора")
        else:
            # Детерминированные правила для offline/mock-режима.
            metrics = state.metrics or {}
            overfit_gap = metrics.get("overfit_gap")
            f1 = metrics.get("f1")
            recall = metrics.get("recall")
            precision = metrics.get("precision")

            if overfit_gap is not None and float(overfit_gap) > 0.2:
                candidate = dict(params)
                if candidate.get("max_depth") is not None:
                    candidate["max_depth"] = max(2, int(candidate["max_depth"]) - 1)
                if "min_samples_leaf" in candidate:
                    candidate["min_samples_leaf"] = max(2, int(candidate["min_samples_leaf"]) * 2)
                if "n_estimators" in candidate:
                    candidate["n_estimators"] = min(int(candidate["n_estimators"]), 250)
                if "learning_rate" in candidate:
                    candidate["learning_rate"] = max(0.01, round(float(candidate["learning_rate"]) * 0.7, 3))
                notes.append("Снижена сложность модели из-за разрыва train/test")

            threshold = float(params.get("threshold", state.threshold or 0.5))
            threshold_analysis = metrics.get("threshold_analysis") or {}
            if threshold_analysis.get("f1") and f1 is not None:
                improvement = float(threshold_analysis["f1"]) - float(f1)
                if improvement > 0.05:
                    threshold = float(threshold_analysis.get("threshold", threshold))
                    notes.append(f"Порог скорректирован до {threshold} по threshold_analysis")
            if recall is not None and float(recall) < 0.5:
                threshold = max(0.2, round(threshold - 0.1, 2))
                notes.append("Порог снижен для повышения recall (риск оттока)")
            if precision is not None and float(precision) < 0.45:
                threshold = min(0.85, round(threshold + 0.1, 2))
                notes.append("Порог повышен для повышения precision")
            if 0 < threshold < 1:
                params["threshold"] = threshold
                overrides["threshold"] = threshold

            if state.task_type == "timeseries":
                diagnostics = metrics.get("diagnostics") or {}
                ljung = diagnostics.get("ljung_box") or {}
                if ljung.get("p_value") is not None and float(ljung["p_value"]) < 0.05:
                    notes.append("Остатки автокоррелированы — предпочтительна SARIMA")
                    state.metadata["preferred_model"] = "fit_sarima"
                    period = int(state.metadata.get("seasonality") or 0)
                    if period > 1:
                        overrides["seasonal_order"] = [1, 1, 1, period]
            else:
                poor = (f1 is not None and float(f1) < 0.55) or not state.validation_passed
                rag_model = state.rag_context[0].get("best_model") if state.rag_context else None
                if poor and rag_model in available and rag_model != state.model_type:
                    state.metadata["preferred_model"] = rag_model
                    notes.append(f"По мотивам RAG выбрана альтернативная модель {rag_model}")

            if params != (state.model_params or {}):
                state.model_params = params

        state.metadata["editor_param_overrides"] = self._filter_overrides(
            state.model_type, {**(state.metadata.get("editor_param_overrides") or {}), **overrides}
        )
        state.metadata["editor_notes"] = notes
        state.editor_changed = bool(
            state.metadata["editor_param_overrides"]
            or state.metadata.get("preferred_model")
            or state.model_params != state.editor_original_params
        )
        return state

    async def _try_llm_edit(
        self, state: ForecastState, available: set[str], issues: list[str]
    ) -> bool:
        """Пробует LLM-редактора; при любой неудаче оставляет детерминированные правила."""
        if self.llm is None or self.llm.provider_name == "mock":
            return False
        tool = tool_registry.get(state.model_type or "")
        allowed_fields = sorted(tool.args_model.model_fields) if tool else []
        prompt = (
            f"Модель: {state.model_type}. Параметры: {json.dumps(state.model_params or {}, ensure_ascii=False)}.\n"
            f"Доступные модели: {sorted(available)}.\n"
            f"Допустимые гиперпараметры текущей модели: {allowed_fields}.\n"
            f"Замечания Validator: {state.validation_issues}.\n"
            f"Предложения Critic: {state.critic_suggestions}.\n"
            f"Метрики: {json.dumps(state.metrics or {}, ensure_ascii=False)[:1000]}.\n"
            "Верни только JSON."
        )
        try:
            raw = await self._call_llm(
                prompt, system=SYSTEM_PROMPT, request_id=state.task_id, metadata={"issues": issues}
            )
            if not raw.strip():
                state.editor_failed = True
                return False
            from backend.core.llm.providers.utils import extract_json

            payload = extract_json(raw) or {}
            if payload.get("action") == "no_change":
                return False
            model_type = payload.get("model_type")
            if model_type in available and model_type != state.model_type:
                state.metadata["preferred_model"] = model_type
            arguments = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
            filtered = self._filter_overrides(state.model_type, arguments)
            if filtered:
                state.metadata["editor_param_overrides"] = filtered
                state.model_params = {**(state.model_params or {}), **filtered}
            return bool(filtered or state.metadata.get("preferred_model"))
        except Exception:  # noqa: BLE001
            state.editor_failed = True
            return False

    @staticmethod
    def _filter_overrides(model_type: Optional[str], overrides: dict[str, Any]) -> dict[str, Any]:
        tool = tool_registry.get(model_type or "")
        if tool is None:
            return {}
        fields = set(tool.args_model.model_fields)
        return {key: value for key, value in overrides.items() if key in fields}

    @staticmethod
    def _note(state: ForecastState, note: str) -> None:
        notes = list(state.metadata.get("editor_notes") or [])
        notes.append(note)
        state.metadata["editor_notes"] = notes

    def summary(self, state: ForecastState) -> str:
        notes = state.metadata.get("editor_notes") or []
        if state.critic_failed:
            return "Editor пропущен: critic_failed."
        if not notes:
            return "Изменения не требуются."
        status = "изменён" if state.editor_changed else "без изменений"
        return f"Editor {status}: " + "; ".join(map(str, notes))
