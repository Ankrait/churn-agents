"""Детерминированный Mock-провайдер.

Позволяет запускать всю мультиагентную систему без Ollama и внешних API.
Он эмулирует корректный Tool Calling по метаданным задачи, поэтому подходит
для тестов, демо и CI.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from backend.core.llm.providers.base import BaseLLMProvider, ProviderResponse
from backend.core.models import ToolCall


def _tool_names(tools: list[dict[str, Any]]) -> list[str]:
    return [tool.get("function", {}).get("name", "") for tool in tools]


def _default_args(tool: str, metadata: dict[str, Any]) -> dict[str, Any]:
    rows = int(metadata.get("rows_train") or metadata.get("rows") or 0)
    threshold = float(metadata.get("threshold", 0.5))
    if tool == "fit_logistic_regression":
        return {"C": 1.0, "max_iter": 1000, "class_weight": "balanced", "threshold": threshold}
    if tool == "fit_random_forest":
        return {
            "n_estimators": 300 if rows > 2000 else 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "threshold": threshold,
        }
    if tool == "fit_tabular_xgboost":
        return {
            "n_estimators": 180,
            "max_depth": 3,
            "learning_rate": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 2.0,
            "threshold": threshold,
        }
    if tool == "fit_gradient_boosting":
        return {
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.08,
            "min_samples_leaf": 2,
            "subsample": 1.0,
            "threshold": threshold,
        }
    if tool == "fit_sarima":
        period = int(metadata.get("seasonality") or 0)
        seasonal = [1, 1, 1, period] if period > 1 else [0, 0, 0, 0]
        return {"order": [1, 1, 1], "seasonal_order": seasonal}
    if tool == "fit_ets":
        period = int(metadata.get("seasonality") or 0)
        return {
            "trend": "add",
            "seasonal": "add" if period > 1 else None,
            "seasonal_periods": period if period > 1 else None,
            "damped_trend": False,
        }
    if tool == "fit_ts_xgboost":
        return {
            "lags": min(24, max(3, int(metadata.get("seasonality") or 3))),
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        }
    return {}


class MockProvider(BaseLLMProvider):
    name = "mock"
    model = "mock-heuristic-v1"

    async def tool_call(
        self,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        metadata = metadata or {}
        names = [name for name in _tool_names(tools) if name]
        if not names:
            raise RuntimeError("MockProvider: не передано ни одного инструмента")
        task_type = metadata.get("task_type", "tabular")
        problem_type = metadata.get("problem_type", "binary_classification")
        iteration = int(metadata.get("iteration", 0))
        previous = metadata.get("previous_model")
        preferred = metadata.get("preferred_model")
        rows = int(metadata.get("rows_train") or metadata.get("rows") or 0)
        features = int(metadata.get("features") or 0)
        missing = float(metadata.get("missing_rate") or 0.0)
        seasonality = int(metadata.get("seasonality") or 0)
        previous_metrics = metadata.get("previous_metrics") or {}
        issues = metadata.get("validation_issues") or []

        reasoning = ""
        if preferred and preferred in names:
            chosen = preferred
            reasoning = f"Пользователь/Editor явно указал модель {preferred}."
        elif task_type == "timeseries":
            if seasonality > 1 and "fit_sarima" in names:
                chosen = "fit_sarima"
                reasoning = "Ряд имеет выраженную сезонность — SARIMA моделирует её явно."
            elif "fit_ets" in names:
                chosen = "fit_ets"
                reasoning = "Короткий/слабо сезонный ряд — ETS устойчивее SARIMA."
            else:
                chosen = names[0]
        else:
            f1 = previous_metrics.get("f1")
            if iteration > 0 and previous and len(names) > 1:
                # Пробуем другую модель
                alternatives = [name for name in names if name != previous]
                if f1 is not None and float(f1) < 0.55 and "fit_tabular_xgboost" in alternatives:
                    chosen = "fit_tabular_xgboost"
                    reasoning = "Предыдущая модель показала низкий F1 — переключаемся на XGBoost."
                else:
                    chosen = alternatives[0]
                    reasoning = f"Предыдущая модель {previous} не прошла проверку — пробуем {chosen}."
            elif rows and rows < 500:
                chosen = "fit_logistic_regression" if "fit_logistic_regression" in names else names[0]
                reasoning = "Мало данных: интерпретируемая логистическая регрессия устойчивее сложных моделей."
            elif features >= 20 or rows >= 3000:
                chosen = "fit_tabular_xgboost" if "fit_tabular_xgboost" in names else names[0]
                reasoning = "Много признаков/строк: XGBoost обычно даёт лучшее качество на табличных данных."
            elif "fit_random_forest" in names:
                chosen = "fit_random_forest"
                reasoning = "Средний объём данных и смешанные признаки: случайный лес — надёжный компромисс."
            else:
                chosen = names[0]
            if missing > 0.2 and "fit_random_forest" in names:
                chosen = "fit_random_forest"
                reasoning += " Высокая доля пропусков — лес устойчив к ним после импутации."
            if problem_type == "regression" and chosen == "fit_logistic_regression":
                chosen = "fit_random_forest" if "fit_random_forest" in names else names[0]
            if issues and "fit_tabular_xgboost" in names and iteration > 0:
                chosen = "fit_tabular_xgboost"
                reasoning += " Учтены замечания Validator."

        args = _default_args(chosen, metadata)
        call = ToolCall(name=chosen, arguments=args, reasoning=reasoning)
        content = json.dumps(
            {"tool": chosen, "arguments": args, "reasoning": reasoning}, ensure_ascii=False
        )
        return ProviderResponse(
            text=content,
            tool_call=call,
            model=self.model,
            provider=self.name,
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=max(1, len(content) // 4),
        )

    async def complete(
        self,
        system: str,
        prompt: str,
        metadata: Optional[dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> ProviderResponse:
        metadata = metadata or {}
        task = metadata.get("task", "text")
        if task == "critic":
            metrics = metadata.get("metrics") or {}
            validation_passed = bool(metadata.get("validation_passed", True))
            issues = metadata.get("validation_issues") or []
            overfit = metadata.get("overfit_gap")
            f1 = float(metrics.get("f1") or 0.0)
            auc = float(metrics.get("roc_auc") or 0.0)
            score = 4.5 + 3.0 * f1 + 2.0 * auc
            if overfit is not None and float(overfit) > 0.2:
                score -= 1.2
            if not validation_passed:
                score -= 2.0
            if issues:
                score -= 0.4 * min(len(issues), 3)
            score = round(max(1.5, min(9.5, score)), 2)
            model = metadata.get("model_type", "модель")
            action = "accept" if score >= 7.0 and validation_passed else "revise"
            reasoning = (
                f"Модель {model}: F1={metrics.get('f1')}, ROC-AUC={metrics.get('roc_auc')}. "
                f"Формальная валидация {'пройдена' if validation_passed else 'не пройдена'}. "
            )
            if issues:
                reasoning += "Замечания: " + "; ".join(map(str, issues[:3])) + ". "
            if overfit is not None and float(overfit) > 0.2:
                reasoning += "Заметен разрыв train/test — риск переобучения. "
            suggestions: list[str] = []
            if score < 7.0:
                suggestions.append("Проверить устойчивость модели и разрыв train/test")
            if not validation_passed:
                suggestions.append("Устранить критичные замечания валидатора")
            payload = {
                "score": score,
                "quality": round(min(10.0, max(0.0, score + 0.3)), 2),
                "robustness": round(min(10.0, max(0.0, score - (1.0 if overfit and float(overfit) > 0.2 else 0.0))), 2),
                "interpretability": round(min(10.0, max(0.0, score)), 2),
                "reasoning": reasoning,
                "suggestions": suggestions,
                "action": action,
            }
            content = json.dumps(payload, ensure_ascii=False)
        else:
            metrics = metadata.get("metrics") or {}
            model = metadata.get("model_type", "выбранная модель")
            content = (
                f"Выбрана модель {model}. Качество: F1={metrics.get('f1')}, "
                f"ROC-AUC={metrics.get('roc_auc')}, accuracy={metrics.get('accuracy')}. "
                "Модель обучена на подготовленных признаках; прогноз сохранён, "
                "диагностика остатков и валидация доступны в отчёте."
            )
        return ProviderResponse(
            text=content,
            model=self.model,
            provider=self.name,
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=max(1, len(content) // 4),
        )
