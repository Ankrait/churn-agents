"""Обучение и оценка классических моделей для табличных задач."""
from __future__ import annotations

import time
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression

from backend.core.config import get_settings
from backend.core.metrics import classification_metrics, regression_metrics
from backend.core.models import ToolResult
from backend.tabular.preprocessing import PreparedDataset
from backend.utils.logging import get_logger

logger = get_logger(__name__)

CLASSIFICATION_TOOLS = {"fit_logistic_regression", "fit_random_forest", "fit_tabular_xgboost", "fit_gradient_boosting"}
REGRESSION_TOOLS = {"fit_random_forest", "fit_tabular_xgboost", "fit_gradient_boosting"}
ALL_TOOLS = CLASSIFICATION_TOOLS | REGRESSION_TOOLS


class ToolExecutionError(RuntimeError):
    pass


def tools_for_problem(problem_type: Optional[str]) -> list[str]:
    if problem_type == "regression":
        return sorted(REGRESSION_TOOLS)
    return sorted(CLASSIFICATION_TOOLS)


def _clean_params(tool: str, params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "fit_logistic_regression": {"C", "max_iter", "class_weight", "threshold", "solver"},
        "fit_random_forest": {
            "n_estimators", "max_depth", "min_samples_leaf", "max_features",
            "class_weight", "threshold", "random_state",
        },
        "fit_tabular_xgboost": {
            "n_estimators", "max_depth", "learning_rate", "subsample",
            "colsample_bytree", "reg_lambda", "scale_pos_weight", "threshold", "random_state",
        },
        "fit_gradient_boosting": {
            "n_estimators", "max_depth", "learning_rate", "min_samples_leaf",
            "subsample", "threshold", "random_state",
        },
    }
    return {key: value for key, value in params.items() if key in allowed.get(tool, set())}


def build_estimator(tool: str, params: dict[str, Any], problem_type: str) -> Any:
    params = _clean_params(tool, params)
    params.pop("threshold", None)
    classification = problem_type != "regression"
    random_state = int(params.pop("random_state", 42))

    if tool == "fit_logistic_regression":
        if not classification:
            raise ToolExecutionError("Логистическая регрессия применима только к классификации")
        allowed = {k: params[k] for k in ("C", "max_iter", "class_weight", "solver") if k in params}
        allowed.setdefault("C", 1.0)
        allowed.setdefault("max_iter", 1000)
        allowed.setdefault("class_weight", "balanced")
        allowed.setdefault("solver", "lbfgs")
        return LogisticRegression(random_state=random_state, **allowed)

    if tool == "fit_random_forest":
        allowed = {
            k: params[k]
            for k in ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight")
            if k in params
        }
        allowed.setdefault("n_estimators", 250)
        allowed.setdefault("max_depth", 10)
        allowed.setdefault("min_samples_leaf", 8)
        allowed.setdefault("max_features", "sqrt")
        if classification:
            allowed.setdefault("class_weight", "balanced")
            allowed.setdefault("n_jobs", -1)
            return RandomForestClassifier(random_state=random_state, **allowed)
        allowed.pop("class_weight", None)
        allowed.setdefault("n_jobs", -1)
        return RandomForestRegressor(random_state=random_state, **allowed)

    if tool == "fit_tabular_xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:  # pragma: no cover
            raise ToolExecutionError("xgboost не установлен") from exc
        allowed = {
            k: params[k]
            for k in (
                "n_estimators", "max_depth", "learning_rate", "subsample",
                "colsample_bytree", "reg_lambda", "scale_pos_weight",
            )
            if k in params
        }
        allowed.setdefault("n_estimators", 180)
        allowed.setdefault("max_depth", 3)
        allowed.setdefault("learning_rate", 0.06)
        allowed.setdefault("subsample", 0.9)
        allowed.setdefault("colsample_bytree", 0.9)
        allowed.setdefault("reg_lambda", 2.0)
        if classification:
            return XGBClassifier(
                random_state=random_state,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
                **allowed,
            )
        allowed.pop("scale_pos_weight", None)
        return XGBRegressor(
            random_state=random_state,
            tree_method="hist",
            n_jobs=1,
            **allowed,
        )

    if tool == "fit_gradient_boosting":
        allowed = {
            k: params[k]
            for k in ("n_estimators", "max_depth", "learning_rate", "min_samples_leaf", "subsample")
            if k in params
        }
        allowed.setdefault("n_estimators", 200)
        allowed.setdefault("max_depth", 3)
        allowed.setdefault("learning_rate", 0.08)
        if classification:
            return GradientBoostingClassifier(random_state=random_state, **allowed)
        return GradientBoostingRegressor(random_state=random_state, **allowed)

    raise ToolExecutionError(f"Неизвестный инструмент: {tool}")


def predict(
    model: Any, X: np.ndarray, problem_type: str, threshold: float = 0.5
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    if problem_type == "regression":
        return np.asarray(model.predict(X), dtype=float), None
    proba = model.predict_proba(X)
    if problem_type == "binary_classification":
        proba = np.asarray(proba)[:, 1]
        return (proba >= threshold).astype(int), proba
    return np.asarray(model.predict(X)), np.asarray(proba)


def _feature_importance(model: Any, feature_names: list[str], top_n: int = 15) -> list[dict[str, Any]]:
    values: Optional[np.ndarray] = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        values = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    if values is None or len(values) != len(feature_names):
        return []
    order = np.argsort(-values)[:top_n]
    total = float(np.sum(np.abs(values))) or 1.0
    return [
        {
            "feature": feature_names[int(i)],
            "importance": round(float(values[int(i)]), 6),
            "share": round(float(values[int(i)]) / total, 4),
        }
        for i in order
    ]


def fit_and_evaluate(
    dataset: PreparedDataset,
    tool: str,
    params: Optional[dict[str, Any]] = None,
    *,
    save_artifacts: bool = True,
    artifact_tag: str = "",
    seed: int = 42,
) -> ToolResult:
    params = dict(params or {})
    problem_type = dataset.problem_type
    if problem_type == "regression" and tool not in REGRESSION_TOOLS:
        raise ToolExecutionError(f"Инструмент {tool} не поддерживает регрессию")
    if problem_type != "regression" and tool not in CLASSIFICATION_TOOLS:
        raise ToolExecutionError(f"Инструмент {tool} не поддерживает классификацию")
    threshold = float(params.get("threshold", 0.5))
    if not 0.0 < threshold < 1.0:
        raise ToolExecutionError("threshold должен быть в интервале (0, 1)")

    if tool == "fit_tabular_xgboost" and problem_type == "binary_classification":
        if "scale_pos_weight" not in params:
            positives = float(np.sum(dataset.y_train == 1))
            negatives = float(np.sum(dataset.y_train == 0))
            if positives > 0:
                params["scale_pos_weight"] = round(negatives / positives, 4)

    started = time.perf_counter()
    model = build_estimator(tool, params, problem_type)
    model.fit(dataset.X_train, dataset.y_train)
    fit_seconds = time.perf_counter() - started

    y_pred, y_proba = predict(model, dataset.X_test, problem_type, threshold)
    y_train_pred, _ = predict(model, dataset.X_train, problem_type, threshold)
    if problem_type == "regression":
        metrics = regression_metrics(dataset.y_test, y_pred, y_train=dataset.y_train)
        train_metrics = regression_metrics(dataset.y_train, y_train_pred)
    else:
        metrics = classification_metrics(dataset.y_test, y_pred, y_proba)
        train_metrics = classification_metrics(dataset.y_train, y_train_pred)
    metrics["train_accuracy" if problem_type != "regression" else "train_mae"] = (
        train_metrics.get("accuracy") if problem_type != "regression" else train_metrics.get("mae")
    )
    metrics["overfit_gap"] = _overfit_gap(metrics, train_metrics, problem_type)

    settings = get_settings()
    timestamp = int(time.time() * 1000)
    tag = artifact_tag or tool
    predictions_path: Optional[str] = None
    model_path: Optional[str] = None
    if save_artifacts:
        predictions_path = str(
            settings.predictions_dir / f"{dataset.dataset_id}_{tag}_{timestamp}.csv"
        )
        frame: dict[str, Any] = {"y_true": dataset.y_test, "y_pred": y_pred}
        if y_proba is not None:
            if np.ndim(y_proba) == 1:
                frame["y_proba"] = y_proba
            else:
                for idx in range(np.shape(y_proba)[1]):
                    frame[f"y_proba_{idx}"] = y_proba[:, idx]
        pd.DataFrame(frame).to_csv(predictions_path, index=False)

        model_path = str(settings.models_dir / f"{dataset.dataset_id}_{tag}_{timestamp}.joblib")
        joblib.dump(
            {
                "model": model,
                "preprocessor": dataset.preprocessor,
                "feature_names": dataset.feature_names,
                "tool": tool,
                "params": params,
                "threshold": threshold,
                "problem_type": problem_type,
                "class_names": dataset.class_names,
                "target_column": dataset.target_column,
            },
            model_path,
        )

    return ToolResult(
        tool=tool,
        params=params,
        metrics=metrics,
        predictions_path=predictions_path,
        model_path=model_path,
        feature_importance=_feature_importance(model, dataset.feature_names),
        threshold=threshold,
        fit_seconds=round(fit_seconds, 4),
        artifacts={"train_metrics": train_metrics},
    )


def _overfit_gap(metrics: dict[str, Any], train_metrics: dict[str, Any], problem_type: str) -> Optional[float]:
    if problem_type == "regression":
        test_value = metrics.get("mae")
        train_value = train_metrics.get("mae")
        if test_value is None or train_value in (None, 0):
            return None
        return round(float(test_value) / float(train_value) - 1.0, 4)
    test_value = metrics.get("f1")
    train_value = train_metrics.get("f1")
    if test_value is None or train_value in (None, 0):
        return None
    return round(float(train_value) - float(test_value), 4)
