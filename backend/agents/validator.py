"""Validator: формальные проверки прогноза и статистическая диагностика."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.base import BaseAgent
from backend.core.models import ForecastState
from backend.data.datasets import DatasetStore
from backend.tabular.preprocessing import PreparedDataset
from backend.timeseries.preprocessing import PreparedSeries


class Validator(BaseAgent):
    name = "validator"

    async def process(self, state: ForecastState, session: AsyncSession, span_id: str) -> ForecastState:
        critical: list[str] = []
        warnings: list[str] = []
        if not state.metrics:
            critical.append("Метрики отсутствуют — модель не обучена")
        dataset = DatasetStore.get(state.series_id)
        if isinstance(dataset, PreparedSeries):
            self._validate_timeseries(state, dataset, critical, warnings)
        else:
            self._validate_tabular(state, dataset, critical, warnings)

        state.validation_issues = [f"[critical] {item}" for item in critical] + warnings
        state.validation_passed = not critical
        diagnostics = dict(state.diagnostics or {})
        diagnostics["validator"] = {
            "passed": state.validation_passed,
            "critical": critical,
            "warnings": warnings,
            "checked_at": pd.Timestamp.utcnow().isoformat(),
        }
        state.diagnostics = diagnostics
        return state

    def _validate_tabular(
        self,
        state: ForecastState,
        dataset: PreparedDataset,
        critical: list[str],
        warnings: list[str],
    ) -> None:
        expected = len(dataset.y_test)
        if not state.predictions_path or not Path(state.predictions_path).exists():
            critical.append("Файл прогнозов не найден")
        else:
            try:
                frame = pd.read_csv(state.predictions_path)
                if len(frame) != expected:
                    critical.append(
                        f"Длина прогноза {len(frame)} не совпадает с тестовой выборкой {expected}"
                    )
                if "y_pred" not in frame:
                    critical.append("В прогнозе отсутствует колонка y_pred")
                elif frame["y_pred"].isna().any():
                    critical.append("Прогноз содержит NaN")
                if "y_proba" in frame:
                    proba = frame["y_proba"].to_numpy(dtype=float)
                    if np.any(~np.isfinite(proba)):
                        critical.append("Вероятности содержат NaN/Inf")
                    elif np.any((proba < 0) | (proba > 1)):
                        critical.append("Вероятности выходят за диапазон [0, 1]")
            except Exception as exc:  # noqa: BLE001
                critical.append(f"Не удалось прочитать прогноз: {exc}")

        metrics = state.metrics or {}
        if state.problem_type == "regression":
            if metrics.get("mae") is None or metrics.get("rmse") is None:
                critical.append("Отсутствуют MAE/RMSE")
        else:
            if metrics.get("f1") is None or metrics.get("accuracy") is None:
                critical.append("Отсутствуют Accuracy/F1")
            else:
                if float(metrics["f1"]) < 0.5:
                    warnings.append(f"Низкий F1={metrics['f1']} — качество ниже ожидаемого")
                if metrics.get("roc_auc") is not None and float(metrics["roc_auc"]) < 0.6:
                    warnings.append(f"Низкий ROC-AUC={metrics['roc_auc']}")
                threshold_analysis = metrics.get("threshold_analysis") or {}
                best_f1 = threshold_analysis.get("f1")
                if best_f1 and float(best_f1) - float(metrics["f1"]) > 0.08:
                    warnings.append(
                        f"Порог {threshold_analysis.get('threshold')} даёт F1={best_f1} "
                        f"вместо {metrics['f1']} — стоит скорректировать threshold"
                    )
            class_balance = dataset.summary.get("class_balance") or {}
            if class_balance and min(class_balance.values()) < 0.1:
                if metrics.get("recall") is not None and float(metrics["recall"]) < 0.5:
                    warnings.append("Сильный дисбаланс классов и низкий recall")

        overfit_gap = metrics.get("overfit_gap")
        if overfit_gap is not None and float(overfit_gap) > 0.2:
            warnings.append(f"Разрыв train/test={overfit_gap} — риск переобучения")

    def _validate_timeseries(
        self,
        state: ForecastState,
        series: PreparedSeries,
        critical: list[str],
        warnings: list[str],
    ) -> None:
        if not state.predictions_path or not Path(state.predictions_path).exists():
            critical.append("Файл прогноза не найден")
        else:
            try:
                frame = pd.read_csv(state.predictions_path)
                if len(frame) != series.horizon:
                    critical.append(
                        f"Длина прогноза {len(frame)} не соответствует горизонту {series.horizon}"
                    )
                if "y_pred" in frame and frame["y_pred"].isna().any():
                    critical.append("Прогноз содержит NaN")
                if "y_pred" in frame:
                    predictions = frame["y_pred"].to_numpy(dtype=float)
                    if np.min(series.train) >= 0 and np.min(predictions) < 0:
                        warnings.append("Прогноз содержит отрицательные значения при неотрицательном ряде")
            except Exception as exc:  # noqa: BLE001
                critical.append(f"Не удалось прочитать прогноз: {exc}")
        metrics = state.metrics or {}
        if metrics.get("mae") is None:
            critical.append("Отсутствует MAE")
        diagnostics = metrics.get("diagnostics") or {}
        ljung = diagnostics.get("ljung_box") or {}
        if ljung.get("p_value") is not None and float(ljung["p_value"]) < 0.05:
            warnings.append("Остатки автокоррелированы (Ljung-Box p<0.05)")
        shapiro = diagnostics.get("shapiro_wilk") or {}
        if shapiro.get("p_value") is not None and float(shapiro["p_value"]) < 0.05:
            warnings.append("Остатки не нормальны (Shapiro-Wilk p<0.05) — для прогноза не критично")

    def summary(self, state: ForecastState) -> str:
        validator = (state.diagnostics or {}).get("validator", {})
        return (
            f"Валидация {'пройдена' if state.validation_passed else 'НЕ пройдена'}: "
            f"критичных={len(validator.get('critical', []))}, "
            f"предупреждений={len(validator.get('warnings', []))}."
        )
