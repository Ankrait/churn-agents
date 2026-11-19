"""ModelSelector: RAG + Tool Calling для выбора модели и гиперпараметров."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.base import AgentError, BaseAgent, ReasoningTracer
from backend.core.llm.manager import LLMError, LLMManager
from backend.core.llm.tools import ToolContext, ToolExecutionError, ToolSpec, tool_registry
from backend.core.models import ForecastState
from backend.retrieval.service import retrieval_service
from backend.utils.ids import new_id, utcnow
from backend.utils.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """Ты — агент ModelSelector интеллектуальной системы прогнозирования.
Твоя задача — выбрать РОВНО ОДИН инструмент обучения модели из предоставленного реестра
и подобрать его гиперпараметры по профилю данных и похожим кейсам из RAG.

Правила:
1. НИКОГДА не генерируй Python-код. Только выбор инструмента.
2. Учитывай: тип задачи, объём выборки, число признаков, долю пропусков, дисбаланс классов.
3. Если RAG-кейсы релевантны — опирайся на их лучшие модели, но проверяй применимость.
4. Аргументы должны строго соответствовать JSON-схеме инструмента.
5. Ответ — ТОЛЬКО валидный JSON: {"tool": "<name>", "arguments": {...}, "reasoning": "<1-2 предложения>"}.
"""


class ModelSelector(BaseAgent):
    name = "model_selector"

    def __init__(self, tracer: ReasoningTracer, llm: LLMManager):
        super().__init__(tracer, llm)
        self.registry = tool_registry

    async def process(self, state: ForecastState, session: AsyncSession, span_id: str) -> ForecastState:
        available = self.registry.available(state.task_type, state.problem_type)
        if not available:
            raise AgentError("Нет доступных инструментов для данного типа задачи")
        available_names = [tool.name for tool in available]

        rag_started = utcnow()
        rag_started_perf = time.perf_counter()
        rag_cases = await self._retrieve(state, session) if state.use_kb else []
        glossary_text = await self._glossary_context(state, session) if state.use_glossary else ""
        await self.tracer.log(
            span_id=new_id("span"),
            parent_id=span_id,
            agent_name=self.name,
            step="rag.retrieval",
            input_summary=f"task_type={state.task_type}, problem_type={state.problem_type}",
            output_summary="; ".join(
                f"{case['case_id']}:{case['best_model']}({case.get('rrf_score')})" for case in rag_cases
            )
            or "похожие кейсы не найдены",
            parameters={"top_k": len(rag_cases)},
            latency_ms=(time.perf_counter() - rag_started_perf) * 1000,
            started_at=rag_started,
        )

        metadata = self._llm_metadata(state, rag_cases)
        prompt = self._build_prompt(state, available, rag_cases, glossary_text)
        schemas = [tool.openai_schema() for tool in available]

        call = None
        validation_error: Optional[str] = None
        llm_started = utcnow()
        llm_perf = time.perf_counter()
        for attempt in range(1, 4):
            attempt_prompt = prompt
            if validation_error:
                attempt_prompt += (
                    f"\n\nПредыдущая попытка не удалась: {validation_error}. "
                    "Верни ТОЛЬКО корректный JSON, выбрав один инструмент из реестра."
                )
            try:
                call = await self.llm.tool_call(
                    system=SYSTEM_PROMPT,
                    prompt=attempt_prompt,
                    tools=schemas,
                    metadata={**metadata, "attempt": attempt},
                    request_id=state.task_id,
                    agent_name=self.name,
                )
                call, arguments = self._validate_call(call.name, call.arguments, state, available)
                call.arguments = arguments
                self._accumulate_usage(state)
                break
            except (LLMError, ToolExecutionError, ValidationError, AgentError) as exc:
                validation_error = str(exc)[:400]
                logger.warning("model_selector_attempt_failed: %s", validation_error)
                call = None
        await self.tracer.log(
            span_id=new_id("span"),
            parent_id=span_id,
            agent_name=self.name,
            step="llm.tool_call",
            input_summary=f"инструментов={len(available)}, RAG-кейсов={len(rag_cases)}",
            output_summary=(
                f"{call.name} {json.dumps(call.arguments, ensure_ascii=False)}"
                if call
                else "LLM не вернула валидный вызов — использовано правило по умолчанию"
            ),
            model_name=self.llm.model_name,
            parameters={"attempts": attempt, "provider": self.llm.provider_name},
            status="ok" if call else "fallback",
            tokens=(
                (self.llm.last_usage.prompt_tokens + self.llm.last_usage.completion_tokens)
                if self.llm.last_usage
                else 0
            ),
            latency_ms=(time.perf_counter() - llm_perf) * 1000,
            started_at=llm_started,
        )

        if call is None:
            default_name = self._default_tool(state, available_names)
            call = self._default_call(default_name, state)
            call.fallback_used = True
        if call.fallback_used:
            state.metadata["selector_fallback"] = True

        state.model_type = call.name
        state.model_params = dict(call.arguments)
        state.selector_reasoning = call.reasoning or ""
        state.llm_provider = self.llm.provider_name

        tool_started = utcnow()
        tool_perf = time.perf_counter()
        result = await self._execute(call.name, call.arguments, state, span_id)
        if result is None:
            fallback_name = self._fallback_tool(state, available_names, exclude=call.name)
            if fallback_name is None:
                raise AgentError("Не удалось обучить ни одну модель")
            call = self._default_call(fallback_name, state)
            call.fallback_used = True
            state.model_type = call.name
            state.model_params = dict(call.arguments)
            result = await self._execute(call.name, call.arguments, state, span_id)
            if result is None:
                raise AgentError("Не удалось обучить модель (fallback также завершился ошибкой)")

        state.predictions_path = result.predictions_path
        state.model_path = result.model_path
        state.metrics = result.metrics
        state.feature_importance = result.feature_importance
        state.threshold = result.threshold
        state.metadata["fit_seconds"] = result.fit_seconds
        state.metadata["train_metrics"] = result.artifacts.get("train_metrics", {})
        await self.tracer.log(
            span_id=new_id("span"),
            parent_id=span_id,
            agent_name=self.name,
            step="tool.execution",
            input_summary=f"{call.name} {json.dumps(call.arguments, ensure_ascii=False)}",
            output_summary=(
                f"metrics={json.dumps(result.metrics, ensure_ascii=False)[:1500]}; "
                f"fit={result.fit_seconds}s"
            ),
            parameters={"tool": call.name, "params": call.arguments},
            latency_ms=(time.perf_counter() - tool_perf) * 1000,
            started_at=tool_started,
        )
        return state

    async def _retrieve(self, state: ForecastState, session: AsyncSession) -> list[dict[str, Any]]:
        fingerprint = state.metadata.get("fingerprint") or {}
        summary = state.metadata.get("summary") or {}
        query_text = (
            f"Задача {state.task_type}/{state.problem_type}. "
            f"Целевая переменная: {state.target_column}. "
            f"Признаков: {state.metadata.get('features')}. "
            f"Строк: {state.metadata.get('rows_train')}. "
            f"Пропуски: {state.metadata.get('missing_rate')}. "
            f"Дисбаланс: {summary.get('class_balance')}. "
            f"Топ-корреляции: {summary.get('top_correlations')}. "
            "Прогноз оттока клиентов, выбор модели машинного обучения."
        )
        try:
            cases = await retrieval_service.search(
                session,
                fingerprint,
                query_text,
                task_type=state.task_type,
                problem_type=state.problem_type,
                mode=state.retrieval_mode,
            )
        except Exception as exc:  # noqa: BLE001 — RAG не должен ломать пайплайн
            logger.warning("rag_search_failed: %s", exc)
            return []
        state.rag_context = [
            {
                "case_id": case["case_id"],
                "best_model": case["best_model"],
                "metrics": case["metrics"],
                "description": case["description"][:500],
                "rrf_score": case["rrf_score"],
            }
            for case in cases
        ]
        return cases

    async def _glossary_context(self, state: ForecastState, session: AsyncSession) -> str:
        from backend.db import repositories as repo

        query = "отток" if state.task_type == "tabular" else "прогноз"
        try:
            rows = await repo.search_glossary(session, query=query, limit=12)
        except Exception as exc:  # noqa: BLE001
            logger.warning("glossary_lookup_failed: %s", exc)
            return ""
        if not rows:
            return ""
        return "\n".join(f"- {row.term}: {row.definition[:220]}" for row in rows[:8])

    def _llm_metadata(self, state: ForecastState, rag_cases: list[dict[str, Any]]) -> dict[str, Any]:
        summary = state.metadata.get("summary") or {}
        overrides = state.metadata.get("editor_param_overrides") or {}
        return {
            "task_type": state.task_type,
            "problem_type": state.problem_type,
            "rows_train": state.metadata.get("rows_train"),
            "rows": state.metadata.get("rows_train"),
            "features": state.metadata.get("features"),
            "missing_rate": state.metadata.get("missing_rate"),
            "seasonality": state.metadata.get("seasonality"),
            "iteration": state.iteration,
            "previous_model": state.model_type,
            "previous_metrics": state.metrics or {},
            "validation_issues": state.validation_issues,
            "preferred_model": state.metadata.get("preferred_model"),
            "threshold": overrides.get("threshold", state.threshold),
            "rag_top_model": rag_cases[0]["best_model"] if rag_cases else None,
            "problem_balance": summary.get("class_balance"),
        }

    def _build_prompt(
        self,
        state: ForecastState,
        available: list[ToolSpec],
        rag_cases: list[dict[str, Any]],
        glossary_text: str = "",
    ) -> str:
        summary = state.metadata.get("summary") or {}
        profile = {
            "task_type": state.task_type,
            "problem_type": state.problem_type,
            "target": state.target_column,
            "rows_train": state.metadata.get("rows_train"),
            "rows_test": state.metadata.get("rows_test"),
            "features": state.metadata.get("features"),
            "missing_rate": state.metadata.get("missing_rate"),
            "positive_rate": state.metadata.get("positive_rate"),
            "class_balance": summary.get("class_balance"),
            "top_correlations": summary.get("top_correlations", [])[:5],
            "seasonality": state.metadata.get("seasonality"),
            "horizon": state.horizon,
        }
        rag_text = "нет релевантных кейсов"
        if rag_cases:
            rag_lines = []
            for case in rag_cases[:5]:
                rag_lines.append(
                    f"- {case['case_id']}: модель={case['best_model']}, "
                    f"метрики={json.dumps(case['metrics'], ensure_ascii=False)[:300]}, "
                    f"описание={case['description'][:350]}"
                )
            rag_text = "\n".join(rag_lines)
        history = ""
        if state.iteration > 0 and state.model_type:
            history = (
                f"\nИтерация {state.iteration + 1}. Предыдущая модель: {state.model_type}, "
                f"метрики: {json.dumps(state.metrics or {}, ensure_ascii=False)[:600]}, "
                f"замечания: {state.validation_issues}. "
                "Предложи другую модель или скорректируй гиперпараметры."
            )
        preferred = state.metadata.get("preferred_model")
        preference = f"\nПредпочтительная модель (обязательна): {preferred}." if preferred else ""
        overrides = state.metadata.get("editor_param_overrides") or {}
        override_text = (
            f"\nРекомендуемые изменения гиперпараметров от Editor: {json.dumps(overrides, ensure_ascii=False)}."
            if overrides
            else ""
        )
        glossary_block = f"\nОпределения терминов (глоссарий):\n{glossary_text}\n" if glossary_text else ""
        return (
            f"Задача: прогнозирование {'оттока клиентов' if state.task_type == 'tabular' else 'временного ряда'}.\n"
            f"Профиль данных: {json.dumps(profile, ensure_ascii=False)}.\n"
            f"{glossary_block}\n"
            f"Похожие кейсы из базы знаний ({state.retrieval_mode}, RRF):\n{rag_text}\n\n"
            f"Доступные инструменты:\n{self.registry.prompt_catalog(state.task_type, state.problem_type)}\n"
            f"{history}{preference}{override_text}\n\n"
            "Выбери один инструмент и верни JSON. Не добавляй пояснений вне JSON."
        )

    def _validate_call(
        self,
        name: str,
        arguments: dict[str, Any],
        state: ForecastState,
        available: list[ToolSpec],
    ) -> tuple[Any, dict[str, Any]]:
        from backend.core.models import ToolCall

        available_map = {tool.name: tool for tool in available}
        preferred = state.metadata.get("preferred_model")
        if preferred and preferred in available_map and name != preferred:
            name = preferred
            arguments = available_map[name].args_model().model_dump(exclude_none=True)
        tool = available_map.get(name)
        if tool is None:
            raise AgentError(f"Инструмент '{name}' отсутствует в реестре для этой задачи")
        overrides = state.metadata.get("editor_param_overrides") or {}
        allowed = set(tool.args_model.model_fields)
        overrides = {key: value for key, value in overrides.items() if key in allowed}
        merged = {**arguments, **overrides}
        validated = tool.args_model.model_validate(merged)
        call = ToolCall(name=name, arguments=validated.model_dump(exclude_none=True))
        return call, call.arguments

    def _default_tool(self, state: ForecastState, available_names: list[str]) -> str:
        if state.task_type == "timeseries":
            for candidate in ("fit_sarima", "fit_ets", "fit_ts_xgboost"):
                if candidate in available_names:
                    return candidate
        elif state.problem_type == "regression":
            for candidate in ("fit_random_forest", "fit_tabular_xgboost", "fit_gradient_boosting"):
                if candidate in available_names:
                    return candidate
        else:
            rows = int(state.metadata.get("rows_train") or 0)
            order = (
                ("fit_logistic_regression", "fit_random_forest", "fit_tabular_xgboost")
                if rows < 500
                else ("fit_random_forest", "fit_tabular_xgboost", "fit_logistic_regression")
            )
            for candidate in order:
                if candidate in available_names:
                    return candidate
        return available_names[0]

    def _fallback_tool(
        self, state: ForecastState, available_names: list[str], exclude: str
    ) -> Optional[str]:
        order = (
            ("fit_random_forest", "fit_tabular_xgboost", "fit_gradient_boosting", "fit_logistic_regression")
            if state.task_type == "tabular"
            else ("fit_ets", "fit_sarima", "fit_ts_xgboost")
        )
        for candidate in order:
            if candidate in available_names and candidate != exclude:
                return candidate
        return None

    def _default_call(self, name: str, state: ForecastState):
        from backend.core.models import ToolCall

        tool = self.registry.get(name)
        if tool is None:
            raise AgentError(f"Инструмент по умолчанию '{name}' не найден")
        arguments = tool.args_model().model_dump(exclude_none=True)
        overrides = state.metadata.get("editor_param_overrides") or {}
        allowed = set(tool.args_model.model_fields)
        arguments.update({key: value for key, value in overrides.items() if key in allowed})
        return ToolCall(name=name, arguments=arguments, fallback_used=True)

    def _accumulate_usage(self, state: ForecastState) -> None:
        usage = self.llm.last_usage if self.llm else None
        if usage:
            state.llm_tokens += usage.prompt_tokens + usage.completion_tokens

    async def _execute(
        self, name: str, args: dict[str, Any], state: ForecastState, span_id: str
    ) -> Optional[Any]:
        context = ToolContext(
            dataset_id=state.series_id,
            task_type=state.task_type,
            problem_type=state.problem_type,
            horizon=state.horizon,
            save_artifacts=True,
            artifact_tag=f"iter{state.iteration}",
        )
        try:
            return await self.registry.execute(name, args, context)
        except (ToolExecutionError, KeyError, ValueError, ValidationError) as exc:
            logger.warning("tool_execution_failed: %s", exc)
            await self.tracer.log(
                span_id=new_id("span"),
                parent_id=span_id,
                agent_name=self.name,
                step="tool.execution.error",
                input_summary=name,
                output_summary=str(exc)[:1000],
                status="error",
            )
            return None

    def summary(self, state: ForecastState) -> str:
        metrics = state.metrics or {}
        return (
            f"Выбрана модель {state.model_type} (params={json.dumps(state.model_params, ensure_ascii=False)}). "
            f"F1={metrics.get('f1')}, ROC-AUC={metrics.get('roc_auc')}, "
            f"accuracy={metrics.get('accuracy')}. RAG-кейсов: {len(state.rag_context)}."
        )
