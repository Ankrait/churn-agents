"""Critic: LLM-as-a-Judge (0–10) с few-shot и строгим fallback."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.base import Agent
from backend.core.constants import CRITIC_PASS_THRESHOLD
from backend.core.models import ForecastState

SYSTEM_PROMPT = """Ты — Critic (LLM-as-a-Judge) мультиагентной системы прогнозирования оттока клиентов.
Оцени выбранную модель и её гиперпараметры по трём критериям (каждый 0–10):
- quality: качество на тесте (F1, ROC-AUC, accuracy) с учётом дисбаланса классов;
- robustness: устойчивость (разрыв train/test, объём данных, пропуски, риск переобучения);
- interpretability: интерпретируемость и пригодность для бизнес-решения.
Итоговый score — согласованная оценка 0–10 (не среднее арифметическое, а суждение).
Учитывай замечания Validator. Если критичных замечаний нет и score ≥ 7 — action="accept",
иначе action="revise" и перечисли конкретные suggestions.

Верни СТРОГО JSON:
{"score": <0..10>, "quality": <0..10>, "robustness": <0..10>, "interpretability": <0..10>,
 "reasoning": "<обоснование>", "suggestions": ["..."], "action": "accept|revise"}
"""

# Few-shot: универсальный + доменный (churn) + по типу задачи.
FEW_SHOT_UNIVERSAL = """Пример хорошего ответа:
{"score": 8.2, "quality": 8.5, "robustness": 7.8, "interpretability": 8.0,
 "reasoning": "F1=0.72, ROC-AUC=0.84, разрыв train/test 0.04; модель устойчива.",
 "suggestions": [], "action": "accept"}
Пример плохого ответа:
{"score": 4.1, "quality": 5.0, "robustness": 3.2, "interpretability": 5.5,
 "reasoning": "Recall=0.31 при доле оттока 8%: модель пропускает большинство уходящих клиентов.",
 "suggestions": ["Снизить порог классификации", "Использовать class_weight=balanced"],
 "action": "revise"}
"""

FEW_SHOT_DOMAIN = """Домен — прогноз оттока клиентов (customer churn):
- бизнес-стоимость пропуска оттока (false negative) обычно выше стоимости ложного удержания;
- при дисбалансе класса смотри на recall и PR-AUC, а не только accuracy;
- вероятности должны быть откалиброваны для приоритизации клиентов;
- интерпретируемость важна для объяснения причин ухода менеджеру.
"""

FEW_SHOT_TABULAR = """Табличная классификация: проверяй, что модель не переобучена на ID-подобные
признаки, а важность признаков согласуется с бизнес-логикой (контракт, платежи, поддержка).
"""

FEW_SHOT_TIMESERIES = """Временной ряд: проверяй длину горизонта, автокорреляцию остатков
(Ljung-Box), отрицательные прогнозы и соответствие сезонности.
"""


def _extract_json_spans(text: str) -> list[dict[str, Any]]:
    """Сканер с балансировкой скобок: находит все JSON-объекты в ответе LLM."""
    results: list[dict[str, Any]] = []
    depth = 0
    start = -1
    in_string = False
    escape = False
    for index, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                chunk = text[start : index + 1]
                try:
                    parsed = json.loads(chunk)
                    if isinstance(parsed, dict):
                        results.append(parsed)
                except json.JSONDecodeError:
                    pass
                start = -1
    return results


def parse_critic_response(text: str) -> Optional[dict[str, Any]]:
    for payload in reversed(_extract_json_spans(text)):
        if "score" in payload or "overall_score" in payload:
            return payload
    # Fallback-regex, если LLM вернула почти-JSON.
    match = re.search(r'"?score"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', text or "")
    if match:
        return {
            "score": float(match.group(1)),
            "reasoning": text.strip()[:1000],
            "action": "accept" if float(match.group(1)) >= CRITIC_PASS_THRESHOLD else "revise",
        }
    return None


class Critic(Agent):
    name = "critic"
    temperature = 0.0

    async def process(self, state: ForecastState, session: AsyncSession, span_id: str) -> ForecastState:
        metrics = state.metrics or {}
        metadata = {
            "task": "critic",
            "task_type": state.task_type,
            "problem_type": state.problem_type,
            "model_type": state.model_type,
            "metrics": metrics,
            "validation_passed": state.validation_passed,
            "validation_issues": state.validation_issues,
            "overfit_gap": metrics.get("overfit_gap"),
            "class_balance": (state.metadata.get("summary") or {}).get("class_balance"),
            "feature_importance": (state.feature_importance or [])[:5],
            "rag_cases": state.rag_context[:3],
        }
        prompt = self._build_prompt(state)
        try:
            raw = await self._call_llm(
                prompt,
                system=SYSTEM_PROMPT,
                metadata=metadata,
                request_id=state.task_id,
            )
            verdict = parse_critic_response(raw)
            if verdict is None:
                raise ValueError("Critic вернул ответ без корректного JSON")
            score = verdict.get("score", verdict.get("overall_score"))
            score = max(0.0, min(10.0, float(score)))
        except Exception as exc:  # noqa: BLE001 — по ТЗ fallback-оценка не используется
            state.critic_score = None
            state.critic_quality = None
            state.critic_robustness = None
            state.critic_interpretability = None
            state.critic_reasoning = f"Critic недоступен: {type(exc).__name__}: {exc}"
            state.critic_suggestions = []
            state.critic_action = "failed"
            state.critic_passed = False
            state.critic_failed = True
            return state

        suggestions = [str(item) for item in verdict.get("suggestions", []) if str(item).strip()]
        action = str(verdict.get("action", "revise")).lower()
        if action not in {"accept", "revise"}:
            action = "revise"
        passed = score >= CRITIC_PASS_THRESHOLD and state.validation_passed
        if not passed:
            action = "revise"
        state.critic_score = round(score, 2)
        state.critic_quality = _score(verdict.get("quality"), score)
        state.critic_robustness = _score(verdict.get("robustness"), score)
        state.critic_interpretability = _score(verdict.get("interpretability"), score)
        state.critic_reasoning = str(verdict.get("reasoning", ""))[:2000]
        state.critic_suggestions = suggestions
        state.critic_action = action
        state.critic_passed = passed
        state.critic_failed = False
        return state

    def _build_prompt(self, state: ForecastState) -> str:
        summary = state.metadata.get("summary") or {}
        task_hint = FEW_SHOT_TABULAR if state.task_type == "tabular" else FEW_SHOT_TIMESERIES
        return (
            f"{FEW_SHOT_UNIVERSAL}\n{FEW_SHOT_DOMAIN}\n{task_hint}\n"
            f"Задача: {state.task_type}/{state.problem_type}, цель={state.target_column}.\n"
            f"Профиль данных: строк train={state.metadata.get('rows_train')}, "
            f"признаков={state.metadata.get('features')}, "
            f"пропуски={state.metadata.get('missing_rate')}, "
            f"баланс классов={summary.get('class_balance')}.\n"
            f"Выбранная модель: {state.model_type}, параметры: "
            f"{json.dumps(state.model_params or {}, ensure_ascii=False)}.\n"
            f"Метрики на тесте: {json.dumps(state.metrics or {}, ensure_ascii=False)[:1500]}.\n"
            f"Валидация: {'пройдена' if state.validation_passed else 'не пройдена'}; "
            f"замечания: {state.validation_issues}.\n"
            f"Важность признаков: {json.dumps((state.feature_importance or [])[:5], ensure_ascii=False)}.\n"
            f"Похожие кейсы RAG: {json.dumps(state.rag_context[:3], ensure_ascii=False)[:900]}.\n"
            "Верни только JSON."
        )

    def summary(self, state: ForecastState) -> str:
        if state.critic_failed:
            return f"Critic FAILED: {state.critic_reasoning}"
        return (
            f"Critic score={state.critic_score}/10, action={state.critic_action}, "
            f"passed={state.critic_passed}. {state.critic_reasoning[:300]}"
        )


def _score(value: Any, default: float) -> float:
    try:
        return round(max(0.0, min(10.0, float(value))), 2)
    except (TypeError, ValueError):
        return round(default, 2)
