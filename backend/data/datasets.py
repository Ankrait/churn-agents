"""Реестр подготовленных датасетов.

Между агентами передаётся только `dataset_id`/путь; тяжёлые массивы
кешируются в памяти процесса и на диске (joblib).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from backend.core.config import get_settings
from backend.tabular.preprocessing import PreparedDataset
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class DatasetStore:
    _cache: dict[str, PreparedDataset] = {}

    @classmethod
    def put(cls, dataset: PreparedDataset) -> None:
        cls._cache[dataset.dataset_id] = dataset

    @classmethod
    def has(cls, dataset_id: str) -> bool:
        if dataset_id in cls._cache:
            return True
        return (get_settings().prepared_dir / f"{dataset_id}.joblib").exists()

    @classmethod
    def get(cls, dataset_id: str) -> PreparedDataset:
        dataset = cls._cache.get(dataset_id)
        if dataset is not None:
            return dataset
        path = get_settings().prepared_dir / f"{dataset_id}.joblib"
        if not path.exists():
            raise KeyError(f"Подготовленный датасет '{dataset_id}' не найден")
        dataset = PreparedDataset.load(path)
        cls._cache[dataset_id] = dataset
        logger.debug("dataset_loaded_from_disk", extra={"extra_fields": {"dataset_id": dataset_id}})
        return dataset

    @classmethod
    def evict(cls, dataset_id: str) -> None:
        cls._cache.pop(dataset_id, None)

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()

    @classmethod
    def save(cls, dataset: PreparedDataset, path: Optional[Path] = None) -> Path:
        cls.put(dataset)
        return dataset.save(path)
