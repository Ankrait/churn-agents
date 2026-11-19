"""DataAnalyst: подготовка таблицы/временного ряда и EDA."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.base import AgentError, BaseAgent
from backend.core.llm.manager import LLMManager
from backend.core.models import ForecastState
from backend.data.datasets import DatasetStore
from backend.tabular.preprocessing import PreparedDataset, TablePreparationError, prepare_tabular
from backend.timeseries.preprocessing import PreparedSeries, prepare_timeseries
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class DataAnalyst(BaseAgent):
    name = "data_analyst"

    def __init__(self, tracer, llm: Optional[LLMManager] = None):
        super().__init__(tracer, llm)

    async def process(self, state: ForecastState, session: AsyncSession, span_id: str) -> ForecastState:
        if not state.dataset_path:
            raise AgentError("Не задан путь к датасету")
        try:
            if state.task_type == "timeseries":
                self._prepare_timeseries(state)
            else:
                self._prepare_tabular(state)
        except TablePreparationError as exc:
            raise AgentError(f"Ошибка подготовки данных: {exc}") from exc
        state.status = "running"
        return state

    def _prepare_tabular(self, state: ForecastState) -> None:
        dataset: PreparedDataset = prepare_tabular(
            state.dataset_path,
            target_column=state.target_column,
            dataset_id=state.series_id,
        )
        DatasetStore.put(dataset)
        state.target_column = dataset.target_column
        state.problem_type = dataset.problem_type  # type: ignore[assignment]
        state.prepared_path = str(dataset.save())
        state.metadata.update(
            {
                "summary": dataset.summary,
                "rows_train": len(dataset.y_train),
                "rows_test": len(dataset.y_test),
                "features": len(dataset.feature_names),
                "missing_rate": dataset.summary.get("missing_rate", 0.0),
                "positive_rate": dataset.positive_rate,
                "fingerprint": dataset.fingerprint,
                "scoring_rows": len(dataset.y_test),
            }
        )
        state.diagnostics = {
            "summary": dataset.summary,
            "problem_type": dataset.problem_type,
            "numeric_features": dataset.numeric_features,
            "categorical_features": dataset.categorical_features,
            "dropped_columns": dataset.dropped_columns,
            "test_rows": int(len(dataset.y_test)),
        }
        state.rag_context = []

    def _prepare_timeseries(self, state: ForecastState) -> None:
        series: PreparedSeries = prepare_timeseries(
            state.dataset_path,
            target_column=state.target_column,
            freq=state.freq,
            horizon=max(1, state.horizon),
            dataset_id=state.series_id,
        )
        DatasetStore.put(series)
        state.target_column = series.target_column
        state.problem_type = "forecasting"
        state.prepared_path = str(series.save())
        diagnostics = self._timeseries_diagnostics(series)
        state.metadata.update(
            {
                "summary": series.summary,
                "rows_train": len(series.train),
                "rows_test": len(series.test),
                "features": 1 + len(series.fingerprint),
                "seasonality": series.seasonality,
                "freq": series.freq,
                "fingerprint": series.fingerprint,
            }
        )
        state.diagnostics = diagnostics

    def _timeseries_diagnostics(self, series: PreparedSeries) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {"summary": series.summary}
        try:
            from statsmodels.tsa.stattools import adfuller

            adf = adfuller(series.train, autolag="AIC")
            diagnostics["adf_test"] = {
                "statistic": round(float(adf[0]), 4),
                "p_value": round(float(adf[1]), 6),
                "stationary": bool(adf[1] < 0.05),
            }
        except Exception as exc:  # noqa: BLE001
            diagnostics["adf_test"] = {"error": str(exc)}
        try:
            from statsmodels.tsa.seasonal import STL

            period = series.seasonality
            if period > 1 and len(series.train) >= 2 * period:
                decomposition = STL(np.asarray(series.train, dtype=float), period=period).fit()
                diagnostics["stl"] = {
                    "trend_strength": round(
                        float(max(0.0, 1 - np.var(decomposition.resid) / max(np.var(decomposition.trend + decomposition.resid), 1e-9))),
                        4,
                    ),
                    "seasonal_strength": round(
                        float(max(0.0, 1 - np.var(decomposition.resid) / max(np.var(decomposition.seasonal + decomposition.resid), 1e-9))),
                        4,
                    ),
                    "period": period,
                }
            else:
                diagnostics["stl"] = {"note": "ряд слишком короткий для STL"}
        except Exception as exc:  # noqa: BLE001
            diagnostics["stl"] = {"error": str(exc)}
        return diagnostics

    def summary(self, state: ForecastState) -> str:
        meta = state.metadata or {}
        if state.task_type == "timeseries":
            summary = meta.get("summary", {})
            return (
                f"Ряд подготовлен: {summary.get('rows', '?')} наблюдений, "
                f"частота={summary.get('freq')}, сезонность={meta.get('seasonality', '?')}, "
                f"горизонт={state.horizon}. "
                f"ADF p-value={state.diagnostics.get('adf_test', {}).get('p_value') if state.diagnostics else None}."
            )
        return (
            f"Таблица подготовлена: {meta.get('rows_train', '?')} train / {meta.get('rows_test', '?')} test, "
            f"признаков={meta.get('features', '?')}, тип={state.problem_type}, "
            f"пропуски={meta.get('missing_rate', 0):.3f}, положительный класс={meta.get('positive_rate')}."
        )
