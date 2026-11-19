"""Ансамбль моделей: обучение нескольких кандидатов и усреднение вероятностей."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from backend.core.metrics import classification_metrics, regression_metrics
from backend.tabular.preprocessing import PreparedDataset, prepare_tabular
from backend.tabular.training import build_estimator, predict
from backend.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_TOOLS = (
    "fit_logistic_regression",
    "fit_random_forest",
    "fit_tabular_xgboost",
)
DEFAULT_REGRESSION_TOOLS = ("fit_random_forest", "fit_gradient_boosting", "fit_tabular_xgboost")


class EnsembleError(ValueError):
    pass


def _load_dataset(
    prepared_path: Optional[str], dataset_path: Optional[str], target_column: Optional[str]
) -> PreparedDataset:
    if prepared_path and Path(prepared_path).exists():
        try:
            return PreparedDataset.load(prepared_path)
        except Exception as exc:  # noqa: BLE001
            raise EnsembleError(f"Не удалось загрузить подготовленный датасет: {exc}") from exc
    if dataset_path:
        try:
            return prepare_tabular(dataset_path, target_column=target_column)
        except Exception as exc:  # noqa: BLE001
            raise EnsembleError(f"Не удалось подготовить датасет: {exc}") from exc
    raise EnsembleError("Нужен prepared_path задачи или dataset_path")


def run_ensemble(
    *,
    prepared_path: Optional[str] = None,
    dataset_path: Optional[str] = None,
    target_column: Optional[str] = None,
    tools: Optional[list[str]] = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    dataset = _load_dataset(prepared_path, dataset_path, target_column)
    problem_type = dataset.problem_type
    if tools is None:
        tools = list(
            DEFAULT_REGRESSION_TOOLS if problem_type == "regression" else DEFAULT_TOOLS
        )
    tools = [tool for tool in tools if tool]
    if not tools:
        raise EnsembleError("Не передан ни один инструмент")

    members: list[dict[str, Any]] = []
    probability_matrix: list[np.ndarray] = []
    prediction_matrix: list[np.ndarray] = []
    used_tools: list[str] = []
    for tool in tools:
        try:
            model = build_estimator(tool, {}, problem_type)
            model.fit(dataset.X_train, dataset.y_train)
            y_pred, y_proba = predict(model, dataset.X_test, problem_type, threshold)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ensemble_member_failed: %s (%s)", tool, exc)
            members.append({"tool": tool, "error": str(exc)})
            continue
        if problem_type == "regression":
            metrics = regression_metrics(dataset.y_test, y_pred)
        else:
            metrics = classification_metrics(dataset.y_test, y_pred, y_proba)
        members.append({"tool": tool, "metrics": metrics})
        used_tools.append(tool)
        prediction_matrix.append(np.asarray(y_pred))
        if y_proba is not None:
            probability_matrix.append(np.asarray(y_proba))
    if not used_tools:
        raise EnsembleError("Ни одной модели не удалось обучить")

    if problem_type == "regression":
        ensemble_pred = np.mean(np.vstack(prediction_matrix), axis=0)
        ensemble_metrics = regression_metrics(dataset.y_test, ensemble_pred)
        ensemble_prediction: Optional[np.ndarray] = ensemble_pred
    else:
        if probability_matrix:
            stacked = np.vstack(probability_matrix)
            averaged = np.mean(stacked, axis=0)
            if averaged.ndim == 1:
                positive = averaged.reshape(-1)
                y_pred = (positive >= threshold).astype(int)
                ensemble_metrics = classification_metrics(dataset.y_test, y_pred, positive)
            elif averaged.shape[1] == 2:
                positive = averaged[:, 1]
                y_pred = (positive >= threshold).astype(int)
                ensemble_metrics = classification_metrics(dataset.y_test, y_pred, positive)
            else:
                y_pred = np.argmax(averaged, axis=1)
                ensemble_metrics = classification_metrics(dataset.y_test, y_pred, averaged)
        else:
            votes = np.vstack(prediction_matrix)
            y_pred = np.round(np.mean(votes, axis=0)).astype(int)
            ensemble_metrics = classification_metrics(dataset.y_test, y_pred, None)
        ensemble_prediction = y_pred

    key = "rmse" if problem_type == "regression" else "f1"
    reverse = problem_type == "regression"
    ranked = sorted(
        [member for member in members if member.get("metrics")],
        key=lambda member: member["metrics"].get(key, float("inf") if reverse else -1),
        reverse=not reverse,
    )
    winner = ranked[0]["tool"] if ranked else None
    return {
        "problem_type": problem_type,
        "tools": used_tools,
        "members": members,
        "ensemble_metrics": ensemble_metrics,
        "winner": winner,
        "threshold": threshold,
        "n_test": int(len(dataset.y_test)),
        "predictions": None if ensemble_prediction is None else np.asarray(ensemble_prediction).tolist()[:50],
        "target_column": dataset.target_column,
    }
