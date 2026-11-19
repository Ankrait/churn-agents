"""Метрики качества, диагностика остатков и статистические тесты.

Поддерживаются как табличные задачи (классификация/регрессия), так и
временные ряды (MAE/RMSE/MAPE/MASE/WAPE + Ljung-Box/Shapiro-Wilk).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def _f(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return round(result, 6)


def tune_threshold(y_true: Sequence[int], y_proba: Sequence[float]) -> dict[str, float]:
    """Подбор порога по F1 на сетке 0.05..0.95."""
    y_true_arr = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.951, 0.05):
        pred = (proba >= threshold).astype(int)
        score = f1_score(y_true_arr, pred, zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(threshold), float(score)
    return {"threshold": round(best_t, 2), "f1": _f(best_f1) or 0.0}


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    y_proba: Optional[Sequence[float]] = None,
    labels: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    binary = len(np.unique(y_true_arr)) <= 2
    average = "binary" if binary else "weighted"
    result: dict[str, Any] = {
        "accuracy": _f(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": _f(precision_score(y_true_arr, y_pred_arr, average=average, zero_division=0)),
        "recall": _f(recall_score(y_true_arr, y_pred_arr, average=average, zero_division=0)),
        "f1": _f(f1_score(y_true_arr, y_pred_arr, average=average, zero_division=0)),
        "n_samples": int(len(y_true_arr)),
    }
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    result["confusion_matrix"] = cm.tolist()
    if y_proba is not None and len(y_proba) == len(y_true_arr):
        proba = np.asarray(y_proba, dtype=float)
        if binary:
            try:
                if len(np.unique(y_true_arr)) == 2:
                    result["roc_auc"] = _f(roc_auc_score(y_true_arr, proba))
                    result["log_loss"] = _f(log_loss(y_true_arr, proba))
            except ValueError:
                pass
            result["threshold_analysis"] = tune_threshold(y_true_arr, proba)
        elif proba.ndim == 2 and proba.shape[1] == len(np.unique(y_true_arr)):
            try:
                result["roc_auc"] = _f(
                    roc_auc_score(y_true_arr, proba, multi_class="ovr", average="weighted")
                )
            except ValueError:
                pass
    return result


def mase(y_true: Sequence[float], y_pred: Sequence[float], y_train: Sequence[float], seasonality: int = 1) -> Optional[float]:
    y_train_arr = np.asarray(y_train, dtype=float)
    seasonality = max(1, int(seasonality))
    if len(y_train_arr) <= seasonality:
        return None
    naive = np.mean(np.abs(y_train_arr[seasonality:] - y_train_arr[:-seasonality]))
    if naive == 0:
        return None
    return _f(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / naive)


def wape(y_true: Sequence[float], y_pred: Sequence[float]) -> Optional[float]:
    denom = np.sum(np.abs(np.asarray(y_true, dtype=float)))
    if denom == 0:
        return None
    return _f(np.sum(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / denom)


def smape(y_true: Sequence[float], y_pred: Sequence[float]) -> Optional[float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    mask = denom != 0
    if not np.any(mask):
        return None
    return _f(np.mean(np.abs(yt[mask] - yp[mask]) / denom[mask]))


def regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    y_train: Optional[Sequence[float]] = None,
    seasonality: int = 1,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    result: dict[str, Any] = {
        "mae": _f(mean_absolute_error(yt, yp)),
        "rmse": _f(np.sqrt(mean_squared_error(yt, yp))),
        "r2": _f(r2_score(yt, yp)) if len(yt) > 1 else None,
        "mape": _f(mean_absolute_percentage_error(yt, yp)) if np.all(yt != 0) else None,
        "smape": smape(yt, yp),
        "wape": wape(yt, yp),
        "n_samples": int(len(yt)),
    }
    if y_train is not None:
        result["mase"] = mase(yt, yp, y_train, seasonality=seasonality)
    return result


def compute_metrics(
    problem_type: str,
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    y_proba: Optional[Sequence[float]] = None,
    y_train: Optional[Sequence[float]] = None,
    seasonality: int = 1,
) -> dict[str, Any]:
    if problem_type in {"binary_classification", "multiclass_classification"}:
        return classification_metrics(y_true, y_pred, y_proba)
    return regression_metrics(y_true, y_pred, y_train=y_train, seasonality=seasonality)


def bootstrap_metric(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), len(yt))
        try:
            value = float(metric_fn(yt[idx], yp[idx]))
        except Exception:  # noqa: BLE001 — пропускаем вырожденные ресемплы
            continue
        if not (math.isnan(value) or math.isinf(value)):
            values.append(value)
    if not values:
        return {"mean": None, "lower": None, "upper": None, "n_boot": 0}
    arr = np.asarray(values)
    return {
        "mean": _f(arr.mean()),
        "lower": _f(np.quantile(arr, alpha / 2)),
        "upper": _f(np.quantile(arr, 1 - alpha / 2)),
        "n_boot": int(len(arr)),
    }


def bootstrap_classification(y_true: Sequence[int], y_proba: Sequence[float], n_boot: int = 400) -> dict[str, Any]:
    yt = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": bootstrap_metric(yt, pred, lambda a, b: accuracy_score(a, b), n_boot),
        "f1": bootstrap_metric(yt, pred, lambda a, b: f1_score(a, b, zero_division=0), n_boot),
        "roc_auc": bootstrap_metric(yt, proba, lambda a, b: roc_auc_score(a, b), n_boot),
    }


def paired_wilcoxon(errors_a: Sequence[float], errors_b: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if len(a) != len(b) or len(a) < 5:
        return {"statistic": None, "p_value": None, "note": "недостаточно наблюдений"}
    if np.allclose(a, b):
        return {"statistic": None, "p_value": 1.0, "note": "ряды идентичны"}
    try:
        stat, p_value = stats.wilcoxon(a, b)
    except ValueError as exc:
        return {"statistic": None, "p_value": None, "note": str(exc)}
    return {"statistic": _f(stat), "p_value": _f(p_value)}


def paired_ttest(errors_a: Sequence[float], errors_b: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if len(a) != len(b) or len(a) < 2:
        return {"statistic": None, "p_value": None, "note": "недостаточно наблюдений"}
    try:
        stat, p_value = stats.ttest_rel(a, b)
    except ValueError as exc:
        return {"statistic": None, "p_value": None, "note": str(exc)}
    return {"statistic": _f(stat), "p_value": _f(p_value)}


def diebold_mariano(errors_a: Sequence[float], errors_b: Sequence[float], h: int = 1) -> dict[str, Any]:
    """Тест Диеболда-Мариано для сравнения точности двух прогнозов."""
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if len(a) != len(b) or len(a) < 10:
        return {"statistic": None, "p_value": None, "note": "недостаточно наблюдений"}
    d = a**2 - b**2
    d_mean = float(d.mean())
    n = len(d)
    # Автоковариация с лагами до h-1 (простая поправка на горизонт)
    gamma = [float(np.cov(d[:-lag], d[lag:])[0, 1]) if lag < n - 1 else 0.0 for lag in range(1, h + 1)]
    var_d = (np.var(d, ddof=1) / n) + 2 * sum((1 - lag / (h + 1)) * g / n for lag, g in enumerate(gamma, start=1))
    if var_d <= 0:
        return {"statistic": None, "p_value": None, "note": "нулевая дисперсия"}
    stat = d_mean / math.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(abs(stat)))
    return {"statistic": _f(stat), "p_value": _f(p_value)}


def ljung_box_test(residuals: Sequence[float], lags: int = 10) -> dict[str, Any]:
    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 10:
        return {"statistic": None, "p_value": None, "note": "недостаточно наблюдений"}
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox

        table = acorr_ljungbox(values, lags=[min(lags, len(values) // 2)], return_df=True)
        return {
            "statistic": _f(table["lb_stat"].iloc[-1]),
            "p_value": _f(table["lb_pvalue"].iloc[-1]),
            "lags": int(min(lags, len(values) // 2)),
        }
    except Exception as exc:  # noqa: BLE001
        return {"statistic": None, "p_value": None, "note": str(exc)}


def shapiro_test(residuals: Sequence[float]) -> dict[str, Any]:
    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return {"statistic": None, "p_value": None, "note": "недостаточно наблюдений"}
    sample = values[:5000]
    try:
        stat, p_value = stats.shapiro(sample)
    except Exception as exc:  # noqa: BLE001
        return {"statistic": None, "p_value": None, "note": str(exc)}
    return {"statistic": _f(stat), "p_value": _f(p_value), "n": int(len(sample))}


def residual_diagnostics(residuals: Sequence[float], lags: int = 10) -> dict[str, Any]:
    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "ljung_box": ljung_box_test(values, lags=lags),
        "shapiro_wilk": shapiro_test(values),
        "mean": _f(values.mean()) if len(values) else None,
        "std": _f(values.std(ddof=1)) if len(values) > 1 else None,
        "n": int(len(values)),
    }


def correction_for_multiple_tests(p_values: Sequence[float]) -> list[Optional[float]]:
    """Поправка Холма-Бонферрони."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None]
    if not indexed:
        return [None] * len(p_values)
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    adjusted: list[Optional[float]] = [None] * len(p_values)
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        value = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, value)
        adjusted[idx] = _f(running_max)
    return adjusted
