"""Тесты метрик качества и статистических проверок."""
from __future__ import annotations

import numpy as np
import pytest

from backend.core.metrics import (
    bootstrap_classification,
    classification_metrics,
    correction_for_multiple_tests,
    diebold_mariano,
    ljung_box_test,
    mase,
    paired_ttest,
    paired_wilcoxon,
    regression_metrics,
    residual_diagnostics,
    shapiro_test,
    smape,
    tune_threshold,
    wape,
)


def test_classification_metrics_binary() -> None:
    y_true = [0, 0, 1, 1, 1, 0, 1, 0]
    y_pred = [0, 1, 1, 1, 0, 0, 1, 0]
    y_proba = [0.1, 0.6, 0.8, 0.7, 0.3, 0.2, 0.9, 0.4]
    metrics = classification_metrics(y_true, y_pred, y_proba)
    assert metrics["n_samples"] == 8
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert "roc_auc" in metrics
    assert "log_loss" in metrics
    assert metrics["threshold_analysis"]["threshold"] >= 0.0
    assert len(metrics["confusion_matrix"]) == 2


def test_classification_metrics_without_proba() -> None:
    metrics = classification_metrics([0, 1, 1], [0, 1, 0])
    assert "roc_auc" not in metrics
    assert metrics["f1"] == pytest.approx(0.6667, abs=1e-3)


def test_tune_threshold_returns_best() -> None:
    result = tune_threshold([0, 0, 1, 1], [0.05, 0.4, 0.6, 0.95])
    assert 0.05 <= result["threshold"] <= 0.95
    assert 0.0 <= result["f1"] <= 1.0


def test_regression_metrics_and_error_helpers() -> None:
    y_true = [1.0, 2.0, 3.0, 4.5]
    y_pred = [1.1, 1.9, 3.2, 4.0]
    metrics = regression_metrics(y_true, y_pred, y_train=[1.0, 2.0, 3.0, 4.0, 5.0])
    assert metrics["mae"] > 0
    assert metrics["rmse"] >= metrics["mae"]
    assert "mase" in metrics
    assert wape(y_true, y_pred) == pytest.approx(metrics["wape"])
    assert 0.0 < smape(y_true, y_pred) < 1.0
    assert mase(y_true, y_pred, [0, 0, 0]) is None
    assert wape([0.0, 0.0], [1.0, 1.0]) is None
    assert smape([0.0, 0.0], [0.0, 0.0]) is None


def test_statistical_tests() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.1, size=40)
    b = a + rng.normal(0.5, 0.1, size=40)
    t_test = paired_ttest(a, b)
    assert t_test["p_value"] is not None and t_test["p_value"] < 0.01
    wilcoxon = paired_wilcoxon(a, b)
    assert wilcoxon["p_value"] is not None
    assert paired_wilcoxon([0.1, 0.2], [0.1, 0.2])["p_value"] is None
    identical = paired_wilcoxon([1.0] * 10, [1.0] * 10)
    assert identical["p_value"] == 1.0
    dm = diebold_mariano(a, b)
    assert dm["statistic"] is not None
    short = diebold_mariano([1.0, 2.0], [1.0, 2.0])
    assert short["p_value"] is None


def test_residual_diagnostics_and_correction() -> None:
    residuals = np.random.default_rng(1).normal(0, 1, size=60)
    diagnostics = residual_diagnostics(residuals)
    assert diagnostics["n"] == 60
    assert "ljung_box" in diagnostics and "shapiro_wilk" in diagnostics
    assert ljung_box_test([0.1] * 5)["p_value"] is None
    assert shapiro_test([1.0, 2.0])["p_value"] is None
    adjusted = correction_for_multiple_tests([0.01, None, 0.04, 0.03])
    assert len(adjusted) == 4
    assert adjusted[1] is None
    assert all(value is None or 0.0 <= value <= 1.0 for value in adjusted)
    assert correction_for_multiple_tests([None]) == [None]


def test_bootstrap_classification() -> None:
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, size=80)
    y_proba = np.clip(y_true * 0.6 + rng.normal(0.2, 0.2, size=80), 0.0, 1.0)
    result = bootstrap_classification(y_true, y_proba, n_boot=60)
    for key in ("accuracy", "f1", "roc_auc"):
        assert set(result[key]) >= {"mean", "lower", "upper", "n_boot"}
        assert result[key]["lower"] <= result[key]["mean"] <= result[key]["upper"]
