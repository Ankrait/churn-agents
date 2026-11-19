"""Статистический «отпечаток» табличного датасета для RAG.

Вектор фиксированной длины (160 значений) описывает распределения,
пропуски, кардинальность категорий и связь признаков с целевой переменной.
Далее Embedder применяет StandardScaler + PCA (см. backend/data/embeddings.py).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd

NUMERIC_BLOCK = 12
NUMERIC_STATS = 11
CATEGORICAL_BLOCK = 6
CATEGORICAL_STATS = 3
GLOBAL_STATS = 10
FINGERPRINT_SIZE = NUMERIC_BLOCK * NUMERIC_STATS + CATEGORICAL_BLOCK * CATEGORICAL_STATS + GLOBAL_STATS


def _safe(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def _entropy(series: pd.Series) -> float:
    counts = series.value_counts(normalize=True, dropna=True)
    if counts.empty:
        return 0.0
    values = counts.to_numpy(dtype=float)
    entropy = -float(np.sum(values * np.log2(np.clip(values, 1e-12, 1.0))))
    max_entropy = math.log2(max(len(values), 2))
    return entropy / max_entropy if max_entropy else 0.0


class TabularFeatureExtractor:
    """Стратегия извлечения признаков для task_type == 'tabular'."""

    task_type = "tabular"

    def extract(
        self,
        df: pd.DataFrame,
        target_column: str,
        problem_type: str,
        numeric_features: Optional[list[str]] = None,
        categorical_features: Optional[list[str]] = None,
    ) -> dict[str, float]:
        if numeric_features is None:
            numeric_features = [
                c for c in df.columns if c != target_column and pd.api.types.is_numeric_dtype(df[c])
            ]
        if categorical_features is None:
            categorical_features = [
                c
                for c in df.columns
                if c != target_column and c not in numeric_features
            ]
        target = df[target_column]
        if problem_type == "regression":
            target_numeric = pd.to_numeric(target, errors="coerce")
        else:
            codes, _ = pd.factorize(target, sort=True)
            target_numeric = pd.Series(codes, index=df.index, dtype=float)

        features: dict[str, float] = {}
        correlations: list[float] = []
        for i in range(NUMERIC_BLOCK):
            prefix = f"num_{i:02d}"
            if i >= len(numeric_features):
                for stat in (
                    "mean", "std", "min", "q25", "q50", "q75", "max",
                    "missing", "skew", "kurt", "corr",
                ):
                    features[f"{prefix}_{stat}"] = 0.0
                continue
            col = numeric_features[i]
            values = pd.to_numeric(df[col], errors="coerce")
            clean = values.replace([np.inf, -np.inf], np.nan)
            corr = clean.corr(target_numeric) if clean.notna().sum() > 2 else 0.0
            corr = _safe(corr)
            correlations.append(abs(corr))
            stats = {
                "mean": clean.mean(),
                "std": clean.std(),
                "min": clean.min(),
                "q25": clean.quantile(0.25),
                "q50": clean.quantile(0.5),
                "q75": clean.quantile(0.75),
                "max": clean.max(),
                "missing": values.isna().mean(),
                "skew": clean.skew(),
                "kurt": clean.kurt(),
                "corr": corr,
            }
            for name, value in stats.items():
                features[f"{prefix}_{name}"] = _safe(value)

        for i in range(CATEGORICAL_BLOCK):
            prefix = f"cat_{i:02d}"
            if i >= len(categorical_features):
                features[f"{prefix}_cardinality"] = 0.0
                features[f"{prefix}_missing"] = 0.0
                features[f"{prefix}_entropy"] = 0.0
                continue
            col = categorical_features[i]
            series = df[col]
            features[f"{prefix}_cardinality"] = min(_safe(series.nunique(dropna=True)) / 30.0, 1.0)
            features[f"{prefix}_missing"] = _safe(series.isna().mean())
            features[f"{prefix}_entropy"] = _safe(_entropy(series))

        counts: dict[str, int] = {}
        if problem_type != "regression":
            counts = {str(k): int(v) for k, v in target.value_counts(dropna=True).items()}
            total = sum(counts.values()) or 1
            probs = np.array([v / total for v in counts.values()])
            class_entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
            class_entropy = class_entropy / math.log2(max(len(probs), 2)) if len(probs) > 1 else 0.0
        else:
            class_entropy = 0.0
        positive_rate = 0.0
        if problem_type == "binary_classification" and len(counts) == 2:
            ordered = [counts[k] for k in sorted(counts)]
            positive_rate = ordered[1] / max(sum(ordered), 1)

        features.update(
            {
                "global_rows_log10": _safe(math.log10(max(len(df), 1))),
                "global_features_norm": min(len(numeric_features) + len(categorical_features) / 20.0, 1.0),
                "global_numeric_norm": min(len(numeric_features) / 20.0, 1.0),
                "global_categorical_norm": min(len(categorical_features) / 20.0, 1.0),
                "global_missing_rate": _safe(df.isna().mean().mean()),
                "global_duplicate_rate": _safe(df.duplicated().mean()),
                "global_positive_rate": _safe(positive_rate),
                "global_class_entropy": _safe(class_entropy),
                "global_mean_abs_corr": _safe(np.mean(correlations)) if correlations else 0.0,
                "global_max_abs_corr": _safe(np.max(correlations)) if correlations else 0.0,
            }
        )
        # Гарантируем стабильную длину и порядок ключей
        ordered = {key: features[key] for key in sorted(features)}
        assert len(ordered) == FINGERPRINT_SIZE, (len(ordered), FINGERPRINT_SIZE)
        return ordered


class TimeseriesFeatureExtractor:
    """Признаки временного ряда: тренд, сезонность, автокорреляции, энтропия."""

    task_type = "timeseries"

    def extract(self, series: np.ndarray, period: int = 12) -> dict[str, float]:
        values = np.asarray(series, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 3:
            return {"length": float(len(values)), "trend": 0.0, "seasonality_strength": 0.0}
        x = np.arange(len(values), dtype=float)
        trend = float(np.polyfit(x, values, 1)[0])
        diffs = np.diff(values)
        acf = [float(np.corrcoef(values[:-lag], values[lag:])[0, 1]) for lag in range(1, min(4, len(values) - 1))]
        acf = [0.0 if math.isnan(v) else v for v in acf]
        hist, _ = np.histogram(values, bins=min(20, max(2, len(values) // 10)))
        probs = hist / max(hist.sum(), 1)
        entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
        seasonality = 0.0
        if len(values) >= 2 * period:
            matrix = values[: len(values) // period * period].reshape(-1, period)
            seasonal_means = matrix.mean(axis=0)
            seasonality = float(np.std(seasonal_means) / (np.std(values) + 1e-9))
        return {
            "length": float(len(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "trend": trend,
            "seasonality_strength": seasonality,
            "entropy": entropy,
            "acf_1": acf[0] if acf else 0.0,
            "acf_2": acf[1] if len(acf) > 1 else 0.0,
            "acf_3": acf[2] if len(acf) > 2 else 0.0,
            "diff_std": float(np.std(diffs)) if len(diffs) else 0.0,
        }
