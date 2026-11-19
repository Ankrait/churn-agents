"""Классические модели временных рядов: SARIMA, ETS, XGBoost на лагах."""
from __future__ import annotations

import time
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from backend.core.config import get_settings
from backend.core.metrics import regression_metrics, residual_diagnostics
from backend.core.models import ToolResult
from backend.tabular.training import ToolExecutionError
from backend.timeseries.preprocessing import PreparedSeries
from backend.utils.logging import get_logger

logger = get_logger(__name__)

TIMESERIES_TOOLS = {"fit_sarima", "fit_ets", "fit_ts_xgboost"}


def _lag_matrix(values: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(lags, len(values)):
        X.append(values[i - lags : i])
        y.append(values[i])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def _fit_sarima(series: PreparedSeries, params: dict[str, Any]) -> tuple[np.ndarray, Any, np.ndarray]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    order = tuple(params.get("order", [1, 1, 1]))
    seasonal_order = tuple(params.get("seasonal_order", [0, 0, 0, 0]))
    model = SARIMAX(
        series.train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    result = model.fit(disp=False)
    forecast = np.asarray(result.forecast(steps=len(series.test)), dtype=float)
    residuals = np.asarray(result.resid, dtype=float)
    return forecast, result, residuals


def _fit_ets(series: PreparedSeries, params: dict[str, Any]) -> tuple[np.ndarray, Any, np.ndarray]:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    trend = params.get("trend")
    seasonal = params.get("seasonal")
    seasonal_periods = params.get("seasonal_periods") or series.seasonality
    use_seasonal = bool(seasonal) and seasonal_periods and len(series.train) >= 2 * seasonal_periods
    model = ExponentialSmoothing(
        series.train,
        trend=trend,
        seasonal="add" if use_seasonal else None,
        seasonal_periods=int(seasonal_periods) if use_seasonal else None,
        damped_trend=bool(params.get("damped_trend", False)),
    )
    result = model.fit(optimized=True)
    forecast = np.asarray(result.forecast(steps=len(series.test)), dtype=float)
    fitted = np.asarray(result.fittedvalues, dtype=float)
    residuals = series.train[: len(fitted)] - fitted
    return forecast, result, residuals


def _fit_ts_xgboost(series: PreparedSeries, params: dict[str, Any]) -> tuple[np.ndarray, Any, np.ndarray]:
    from xgboost import XGBRegressor

    lags = int(params.get("lags", min(24, max(3, series.seasonality))))
    X, y = _lag_matrix(series.train, lags)
    if len(y) < 10:
        raise ToolExecutionError("Слишком мало данных для лаговой модели")
    model = XGBRegressor(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.9)),
        colsample_bytree=float(params.get("colsample_bytree", 0.9)),
        random_state=int(params.get("random_state", 42)),
        tree_method="hist",
        n_jobs=1,
    )
    model.fit(X, y)
    history = list(series.train.astype(float))
    forecast: list[float] = []
    for _ in range(len(series.test)):
        window = np.asarray(history[-lags:], dtype=float).reshape(1, -1)
        value = float(model.predict(window)[0])
        forecast.append(value)
        history.append(value)
    fitted = model.predict(X)
    residuals = y - fitted
    return np.asarray(forecast, dtype=float), model, residuals


def fit_series(
    series: PreparedSeries,
    tool: str,
    params: Optional[dict[str, Any]] = None,
    *,
    save_artifacts: bool = True,
    artifact_tag: str = "",
) -> ToolResult:
    params = dict(params or {})
    if tool not in TIMESERIES_TOOLS:
        raise ToolExecutionError(f"Инструмент {tool} не является моделью временного ряда")
    started = time.perf_counter()
    if tool == "fit_sarima":
        forecast, model, residuals = _fit_sarima(series, params)
    elif tool == "fit_ets":
        forecast, model, residuals = _fit_ets(series, params)
    else:
        forecast, model, residuals = _fit_ts_xgboost(series, params)
    fit_seconds = time.perf_counter() - started

    metrics = regression_metrics(
        series.test, forecast, y_train=series.train, seasonality=series.seasonality
    )
    diagnostics = residual_diagnostics(residuals)
    metrics["diagnostics"] = diagnostics

    settings = get_settings()
    timestamp = int(time.time() * 1000)
    tag = artifact_tag or tool
    predictions_path = None
    model_path = None
    if save_artifacts:
        predictions_path = str(settings.predictions_dir / f"{series.dataset_id}_{tag}_{timestamp}.csv")
        pd.DataFrame({"y_true": series.test, "y_pred": forecast}).to_csv(predictions_path, index=False)
        if tool == "fit_ts_xgboost":
            model_path = str(settings.models_dir / f"{series.dataset_id}_{tag}_{timestamp}.joblib")
            joblib.dump({"model": model, "params": params, "tool": tool}, model_path)

    feature_importance: list[dict[str, Any]] = []
    if tool == "fit_ts_xgboost" and hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        order = np.argsort(-values)[:15]
        feature_importance = [
            {"feature": f"lag_{int(i) + 1}", "importance": round(float(values[int(i)]), 6)}
            for i in order
        ]

    return ToolResult(
        tool=tool,
        params=params,
        metrics=metrics,
        predictions_path=predictions_path,
        model_path=model_path,
        feature_importance=feature_importance,
        fit_seconds=round(fit_seconds, 4),
        artifacts={"residuals": residuals.tolist()[:200], "diagnostics": diagnostics},
    )
