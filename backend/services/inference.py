"""Инференс по сохранённому артефакту модели."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from backend.utils.logging import get_logger

logger = get_logger(__name__)


class InferenceError(ValueError):
    """Ошибка загрузки модели или входных данных."""


def load_artifact(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    if not path.exists():
        raise InferenceError(f"Артефакт модели не найден: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "preprocessor" not in artifact:
        raise InferenceError("Некорректный формат артефакта модели")
    return artifact


def _feature_columns(artifact: dict[str, Any]) -> list[str]:
    preprocessor = artifact["preprocessor"]
    raw = getattr(preprocessor, "feature_names_in_", None)
    columns = [str(name) for name in raw] if raw is not None else []
    if not columns:
        extractor = getattr(preprocessor, "get_feature_names_out", None)
        if extractor is not None:
            columns = [str(name).split("__", 1)[-1] for name in extractor()]
    return columns


def predict_frame(
    artifact: dict[str, Any],
    frame: pd.DataFrame,
    threshold: Optional[float] = None,
) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    preprocessor = artifact["preprocessor"]
    model = artifact["model"]
    problem_type = artifact.get("problem_type", "binary_classification")
    class_names = [str(name) for name in artifact.get("class_names") or []]
    threshold_value = float(threshold if threshold is not None else artifact.get("threshold", 0.5))

    columns = _feature_columns(artifact)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise InferenceError(
            "В batch отсутствуют признаки: " + ", ".join(missing[:10])
        )
    features = frame[columns]
    transformed = preprocessor.transform(features)
    transformed = np.asarray(transformed, dtype=float)

    if problem_type == "regression":
        values = np.asarray(model.predict(transformed), dtype=float)
        return [{"prediction": float(value)} for value in values]

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(transformed), dtype=float)
    else:
        scores = np.asarray(model.decision_function(transformed), dtype=float)
        probabilities = 1.0 / (1.0 + np.exp(-scores))
        probabilities = np.column_stack([1.0 - probabilities, probabilities])

    results: list[dict[str, Any]] = []
    if probabilities.ndim == 1 or probabilities.shape[1] == 1:
        positive = probabilities.reshape(-1)
        for value in positive:
            label = class_names[1] if len(class_names) > 1 else "1"
            results.append(
                {
                    "probability": round(float(value), 6),
                    "prediction": label if float(value) >= threshold_value else (
                        class_names[0] if class_names else "0"
                    ),
                    "threshold": threshold_value,
                }
            )
        return results

    for row in probabilities:
        best = int(np.argmax(row))
        label = class_names[best] if best < len(class_names) else str(best)
        item: dict[str, Any] = {
            "probability": round(float(row[best]), 6),
            "prediction": label,
            "probabilities": {
                class_names[index] if index < len(class_names) else str(index): round(float(value), 6)
                for index, value in enumerate(row)
            },
        }
        if len(row) == 2:
            item["probability"] = round(float(row[1]), 6)
            item["prediction"] = (
                class_names[1] if float(row[1]) >= threshold_value and len(class_names) > 1
                else (class_names[0] if class_names else str(best))
            )
            item["threshold"] = threshold_value
        results.append(item)
    return results


def predict_records(
    model_path: str | Path,
    records: list[dict[str, Any]],
    threshold: Optional[float] = None,
) -> list[dict[str, Any]]:
    if not records:
        return []
    artifact = load_artifact(model_path)
    return predict_frame(artifact, pd.DataFrame(records), threshold=threshold)


def predict_file(
    model_path: str | Path,
    batch_path: str | Path,
    threshold: Optional[float] = None,
) -> list[dict[str, Any]]:
    path = Path(batch_path)
    if not path.exists():
        raise InferenceError(f"Файл batch не найден: {path}")
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    elif path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".json":
        frame = pd.read_json(path)
    else:
        raise InferenceError(f"Неподдерживаемый формат batch: {path.suffix}")
    artifact = load_artifact(model_path)
    return predict_frame(artifact, frame, threshold=threshold)
