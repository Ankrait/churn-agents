"""Предобработка табличных данных для задачи оттока клиентов.

Модуль не зависит от агентов и LLM: это чистый доменный слой.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from backend.core.config import get_settings
from backend.utils.ids import new_id

ID_LIKE = {
    "id",
    "index",
    "idx",
    "row_id",
    "rowid",
    "customer_id",
    "client_id",
    "user_id",
    "uuid",
    "unnamed: 0",
    "customerid",
}
TARGET_CANDIDATES = ("churn", "target", "label", "exited", "attrition", "is_churn", "y")


class TablePreparationError(ValueError):
    """Ошибка подготовки таблицы (нет целевой колонки, мало данных и т.п.)."""


@dataclass
class TableSpec:
    target_column: str
    problem_type: str
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_columns: list[str]
    class_names: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class PreparedDataset:
    dataset_id: str
    target_column: str
    problem_type: str
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_columns: list[str]
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: Any
    class_names: list[str]
    summary: dict[str, Any]
    fingerprint: dict[str, float]
    source_path: Optional[str] = None
    test_index: Optional[list[int]] = None
    positive_rate: Optional[float] = None

    # ── Сохранение / загрузка (state хранит только путь) ─────────────────────
    def save(self, path: Optional[Path] = None) -> Path:
        if path is None:
            path = get_settings().prepared_dir / f"{self.dataset_id}.joblib"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "PreparedDataset":
        return joblib.load(Path(path))

    def metadata(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "target_column": self.target_column,
            "problem_type": self.problem_type,
            "rows_train": int(len(self.y_train)),
            "rows_test": int(len(self.y_test)),
            "features": len(self.feature_names),
            "numeric_features": len(self.numeric_features),
            "categorical_features": len(self.categorical_features),
            "positive_rate": self.positive_rate,
            "summary": self.summary,
        }


def read_table(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise TablePreparationError(f"Файл не найден: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".json":
            return pd.read_json(path)
        for encoding in ("utf-8", "utf-8-sig", "cp1251"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError:
                continue
    except Exception as exc:  # noqa: BLE001
        raise TablePreparationError(f"Не удалось прочитать таблицу: {exc}") from exc
    raise TablePreparationError("Не удалось определить кодировку файла")


def detect_target(df: pd.DataFrame, target_column: Optional[str]) -> str:
    if target_column:
        if target_column not in df.columns:
            raise TablePreparationError(
                f"Колонка '{target_column}' не найдена. Доступные колонки: {list(df.columns)}"
            )
        return target_column
    lowered = {str(col).strip().lower(): col for col in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]
    # Последняя колонка с малым числом уникальных значений
    for col in reversed(list(df.columns)):
        series = df[col]
        if series.dtype == object and series.nunique(dropna=True) <= 10:
            return col
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) <= 10:
            return col
    raise TablePreparationError(
        "Не удалось автоматически определить целевую колонку. Укажите target_column."
    )


def infer_problem_type(target: pd.Series) -> str:
    values = target.dropna()
    if values.empty:
        raise TablePreparationError("Целевая переменная полностью пуста")
    unique = values.nunique()
    if pd.api.types.is_numeric_dtype(values):
        if unique <= 2:
            return "binary_classification"
        if unique <= 12 and float(unique) / max(len(values), 1) < 0.05:
            return "multiclass_classification"
        return "regression"
    return "binary_classification" if unique <= 2 else "multiclass_classification"


def _is_id_like(series: pd.Series, name: str) -> bool:
    if str(name).strip().lower() in ID_LIKE:
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    if len(series) == 0:
        return False
    return series.nunique(dropna=True) / max(len(series), 1) > 0.95


def inspect_table(df: pd.DataFrame, target_column: Optional[str] = None) -> tuple[pd.DataFrame, TableSpec]:
    if df.empty:
        raise TablePreparationError("Таблица пуста")
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    target = detect_target(df, target_column)
    df = df.dropna(subset=[target])
    if len(df) < 20:
        raise TablePreparationError("Слишком мало строк для обучения (нужно ≥ 20)")

    problem_type = infer_problem_type(df[target])
    dropped: list[str] = []
    for col in list(df.columns):
        if col == target:
            continue
        if _is_id_like(df[col], col):
            dropped.append(col)
    df = df.drop(columns=dropped)

    numeric: list[str] = []
    categorical: list[str] = []
    for col in df.columns:
        if col == target:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            if series.nunique(dropna=True) <= 1:
                dropped.append(col)
            else:
                numeric.append(col)
        else:
            if series.nunique(dropna=True) <= 1:
                dropped.append(col)
            else:
                categorical.append(col)
    df = df.drop(columns=[c for c in dropped if c in df.columns and c != target])

    if not numeric and not categorical:
        raise TablePreparationError("Не осталось признаков после удаления служебных колонок")

    class_names: list[str] = []
    if problem_type != "regression":
        class_names = [str(v) for v in sorted(df[target].dropna().unique(), key=lambda v: str(v))]
        if len(class_names) < 2:
            raise TablePreparationError("Целевая переменная содержит только один класс")

    notes: list[str] = []
    if len(categorical) > 20:
        notes.append("Много категориальных признаков — one-hot может быть широким")
    if len(df) > 200_000:
        notes.append("Большая таблица — обучение может занять заметное время")

    spec = TableSpec(
        target_column=target,
        problem_type=problem_type,
        numeric_features=numeric,
        categorical_features=categorical,
        dropped_columns=sorted(set(dropped)),
        class_names=class_names,
        notes=notes,
    )
    return df, spec


def _build_preprocessor(spec: TableSpec) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    max_categories=30,
                ),
            ),
        ]
    )
    transformers = []
    if spec.numeric_features:
        transformers.append(("num", numeric_pipeline, spec.numeric_features))
    if spec.categorical_features:
        transformers.append(("cat", categorical_pipeline, spec.categorical_features))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _top_correlations(
    df: pd.DataFrame, target: str, numeric: list[str], problem_type: str
) -> list[dict[str, Any]]:
    if not numeric:
        return []
    y = df[target]
    if problem_type != "regression":
        # Для классификации используем факт положительного класса / код класса
        codes, _ = pd.factorize(y, sort=True)
        y = pd.Series(codes, index=df.index)
    y = pd.to_numeric(y, errors="coerce")
    result: list[dict[str, Any]] = []
    for col in numeric:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() < 3 or values.nunique(dropna=True) <= 1:
            continue
        corr = values.corr(y)
        if corr is None or pd.isna(corr):
            continue
        result.append({"feature": col, "correlation": round(float(corr), 4)})
    result.sort(key=lambda item: abs(item["correlation"]), reverse=True)
    return result[:8]


def _summary(
    df: pd.DataFrame, spec: TableSpec, train_rows: int, test_rows: int
) -> dict[str, Any]:
    target = df[spec.target_column]
    value_counts = target.value_counts(dropna=False).head(10)
    distribution = {str(k): int(v) for k, v in value_counts.items()}
    class_balance = None
    positive_rate = None
    if spec.problem_type != "regression":
        counts = target.value_counts(normalize=True)
        class_balance = {str(k): round(float(v), 4) for k, v in counts.items()}
        if spec.problem_type == "binary_classification":
            positive_rate = round(float(counts.iloc[0]), 4) if len(counts) else None
            # положительный класс — второй по сортировке
            sorted_counts = target.value_counts(normalize=True).sort_index()
            if len(sorted_counts) == 2:
                positive_rate = round(float(sorted_counts.iloc[1]), 4)
    numeric = df[spec.numeric_features]
    summary = {
        "rows": int(len(df)),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "features": len(spec.numeric_features) + len(spec.categorical_features),
        "numeric_features": len(spec.numeric_features),
        "categorical_features": len(spec.categorical_features),
        "missing_rate": round(float(df.isna().mean().mean()), 4),
        "duplicate_rate": round(float(df.duplicated().mean()), 4),
        "target_column": spec.target_column,
        "target_distribution": distribution,
        "class_balance": class_balance,
        "positive_rate": positive_rate,
        "top_correlations": _top_correlations(
            df, spec.target_column, spec.numeric_features, spec.problem_type
        ),
        "notes": spec.notes,
    }
    if not numeric.empty:
        summary["numeric_stats"] = {
            col: {
                "mean": round(float(numeric[col].mean()), 4),
                "std": round(float(numeric[col].std()), 4),
                "min": round(float(numeric[col].min()), 4),
                "max": round(float(numeric[col].max()), 4),
            }
            for col in spec.numeric_features[:10]
        }
    summary["categorical_cardinality"] = {
        col: int(df[col].nunique(dropna=True)) for col in spec.categorical_features[:20]
    }
    return summary


def _prepared_from_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: TableSpec,
    dataset_id: str,
    source_path: Optional[str],
    test_index: Optional[list[int]] = None,
) -> PreparedDataset:
    preprocessor = _build_preprocessor(spec)
    train_features = train_df[spec.numeric_features + spec.categorical_features]
    test_features = test_df[spec.numeric_features + spec.categorical_features]
    X_train = preprocessor.fit_transform(train_features)
    X_test = preprocessor.transform(test_features)
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    label_encoder = LabelEncoder()
    if spec.problem_type == "regression":
        y_train = train_df[spec.target_column].to_numpy(dtype=float)
        y_test = test_df[spec.target_column].to_numpy(dtype=float)
        class_names: list[str] = []
    else:
        label_encoder.fit(train_df[spec.target_column])
        # Унифицируем классы: если test содержит неизвестный класс, LabelEncoder упадёт — это сигнал о проблеме
        y_train = label_encoder.transform(train_df[spec.target_column])
        y_test = label_encoder.transform(test_df[spec.target_column])
        class_names = [str(v) for v in label_encoder.classes_]

    feature_names = list(preprocessor.get_feature_names_out())
    feature_names = [name.split("__", 1)[-1] for name in feature_names]
    summary = _summary(pd.concat([train_df, test_df], ignore_index=True), spec, len(train_df), len(test_df))

    from backend.tabular.features import TabularFeatureExtractor

    full_df = pd.concat([train_df, test_df], ignore_index=True)
    fingerprint = TabularFeatureExtractor().extract(
        full_df, spec.target_column, spec.problem_type, spec.numeric_features, spec.categorical_features
    )
    positive_rate = summary.get("positive_rate")
    return PreparedDataset(
        dataset_id=dataset_id,
        target_column=spec.target_column,
        problem_type=spec.problem_type,
        feature_names=feature_names,
        numeric_features=spec.numeric_features,
        categorical_features=spec.categorical_features,
        dropped_columns=spec.dropped_columns,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        class_names=class_names,
        summary=summary,
        fingerprint=fingerprint,
        source_path=source_path,
        test_index=test_index,
        positive_rate=positive_rate,
    )


def _split(df: pd.DataFrame, target: str, problem_type: str, test_size: float, seed: int):
    stratify = df[target] if problem_type != "regression" else None
    if stratify is not None:
        min_class = int(stratify.value_counts().min())
        if min_class < 2 or len(df) * test_size < len(stratify.unique()):
            stratify = None
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify)


def prepare_tabular(
    path: Path | str,
    target_column: Optional[str] = None,
    dataset_id: Optional[str] = None,
    test_size: float = 0.25,
    seed: int = 42,
) -> PreparedDataset:
    df = read_table(path)
    df, spec = inspect_table(df, target_column)
    train_df, test_df = _split(df, spec.target_column, spec.problem_type, test_size, seed)
    test_index = [int(index) for index in test_df.index]
    dataset = _prepared_from_frames(
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        spec,
        dataset_id or new_id("ds"),
        str(path),
        test_index=test_index,
    )
    dataset.save()
    return dataset


def prepare_fraction(
    df: pd.DataFrame,
    target_column: str,
    fraction: float,
    dataset_id: str,
    test_size: float = 0.25,
    seed: int = 42,
) -> PreparedDataset:
    """Готовит данные, используя только долю обучающей выборки (для run_eval)."""
    df, spec = inspect_table(df, target_column)
    train_pool, test_df = _split(df, spec.target_column, spec.problem_type, test_size, seed)
    if fraction >= 1.0:
        train_df = train_pool
    else:
        stratify = train_pool[spec.target_column] if spec.problem_type != "regression" else None
        if stratify is not None and int(stratify.value_counts().min()) < 2:
            stratify = None
        try:
            train_df, _ = train_test_split(
                train_pool,
                train_size=max(0.05, min(1.0, fraction)),
                random_state=seed,
                stratify=stratify,
            )
        except ValueError:
            train_df = train_pool.sample(
                frac=max(0.05, min(1.0, fraction)), random_state=seed
            )
    dataset = _prepared_from_frames(
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        spec,
        dataset_id,
        source_path=None,
    )
    return dataset
