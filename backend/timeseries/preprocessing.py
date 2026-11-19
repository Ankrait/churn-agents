"""Подготовка временных рядов (расширяемость системы за пределы табличных задач)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from backend.core.config import get_settings
from backend.tabular.features import TimeseriesFeatureExtractor
from backend.tabular.preprocessing import TablePreparationError, read_table
from backend.utils.ids import new_id

TIME_CANDIDATES = ("timestamp", "datetime", "date", "time", "ds", "ts", "period")


@dataclass
class PreparedSeries:
    dataset_id: str
    target_column: str
    values: np.ndarray
    train: np.ndarray
    test: np.ndarray
    horizon: int
    freq: Optional[str]
    timestamps: list[str]
    seasonality: int
    summary: dict[str, Any]
    fingerprint: dict[str, float]
    source_path: Optional[str] = None

    def save(self, path: Optional[Path] = None) -> Path:
        if path is None:
            path = get_settings().prepared_dir / f"{self.dataset_id}.joblib"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "PreparedSeries":
        return joblib.load(Path(path))

    def metadata(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "target_column": self.target_column,
            "rows": int(len(self.values)),
            "train_rows": int(len(self.train)),
            "test_rows": int(len(self.test)),
            "horizon": self.horizon,
            "freq": self.freq,
            "seasonality": self.seasonality,
            "summary": self.summary,
        }


def _detect_time_column(df: pd.DataFrame, time_column: Optional[str]) -> Optional[str]:
    if time_column:
        if time_column not in df.columns:
            raise TablePreparationError(f"Колонка времени '{time_column}' не найдена")
        return time_column
    lowered = {str(c).lower(): c for c in df.columns}
    for candidate in TIME_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]
    for col in df.columns:
        try:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.8:
                return col
        except Exception:  # noqa: BLE001
            continue
    return None


def _infer_seasonality(freq: Optional[str], values: np.ndarray) -> int:
    freq_map = {
        "H": 24, "h": 24, "D": 7, "d": 7, "W": 52, "w": 52,
        "M": 12, "MS": 12, "ME": 12, "Q": 4, "QS": 4, "Y": 1, "YS": 1,
    }
    base = freq_map.get(freq or "", 1)
    if base > 1:
        return base
    # Оценка по автокорреляции
    if len(values) > 10:
        acf = []
        for lag in range(1, min(len(values) // 2, 60)):
            corr = np.corrcoef(values[:-lag], values[lag:])[0, 1]
            acf.append(0.0 if np.isnan(corr) else float(corr))
        if acf:
            best = int(np.argmax(acf)) + 1
            if acf[best - 1] > 0.4:
                return best
    return 1


def prepare_timeseries(
    path: Path | str,
    target_column: Optional[str] = None,
    time_column: Optional[str] = None,
    freq: Optional[str] = None,
    horizon: int = 24,
    dataset_id: Optional[str] = None,
) -> PreparedSeries:
    df = read_table(path)
    if df.empty:
        raise TablePreparationError("Таблица пуста")
    time_col = _detect_time_column(df, time_column)
    if time_col is None:
        raise TablePreparationError(
            "Не найдена колонка времени. Укажите time_column (date/timestamp)."
        )
    if target_column is None:
        numeric = [c for c in df.columns if c != time_col and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            raise TablePreparationError("Не найдена числовая целевая колонка")
        target_column = numeric[0]
    if target_column not in df.columns:
        raise TablePreparationError(f"Колонка '{target_column}' не найдена")

    frame = df[[time_col, target_column]].copy()
    frame[time_col] = pd.to_datetime(frame[time_col], errors="coerce")
    frame = frame.dropna(subset=[time_col]).sort_values(time_col)
    frame = frame.drop_duplicates(subset=[time_col]).set_index(time_col)
    frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
    missing_before = int(frame[target_column].isna().sum())
    resolved_freq = freq or (pd.infer_freq(frame.index) if len(frame) > 2 else None)
    if resolved_freq:
        frame = frame.resample(resolved_freq).mean()
    frame[target_column] = frame[target_column].interpolate(limit_direction="both")
    frame = frame.dropna(subset=[target_column])
    if len(frame) <= horizon + 10:
        raise TablePreparationError(
            f"Недостаточно данных: {len(frame)} наблюдений при горизонте {horizon}"
        )

    values = frame[target_column].to_numpy(dtype=float)
    seasonality = _infer_seasonality(resolved_freq, values)
    train, test = values[:-horizon], values[-horizon:]
    fingerprint = TimeseriesFeatureExtractor().extract(train, period=max(2, seasonality))
    summary = {
        "rows": int(len(values)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "freq": resolved_freq,
        "start": frame.index[0].isoformat(),
        "end": frame.index[-1].isoformat(),
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
        "missing_filled": missing_before,
        "seasonality": seasonality,
    }
    series = PreparedSeries(
        dataset_id=dataset_id or new_id("ts"),
        target_column=target_column,
        values=values,
        train=train,
        test=test,
        horizon=horizon,
        freq=resolved_freq,
        timestamps=[ts.isoformat() for ts in frame.index],
        seasonality=seasonality,
        summary=summary,
        fingerprint=fingerprint,
        source_path=str(path),
    )
    series.save()
    return series
