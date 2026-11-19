"""Active learning: отбор неуверенных предсказаний для проверки человеком."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db import repositories as repo
from backend.db.models import ActiveLearningItem, ForecastTask
from backend.utils.logging import get_logger

logger = get_logger(__name__)

_EXCLUDED_PREFIXES = ("y_true", "y_pred", "y_proba", "customer_id", "id", "uuid")


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ActiveLearningService:
    async def populate_from_task(
        self, session: AsyncSession, task: ForecastTask, limit: int = 20
    ) -> int:
        """Выбирает `limit` наиболее неуверенных предсказаний задачи."""
        report = task.result_json or {}
        state = task.state_json or {}
        predictions_path = report.get("predictions_path") or state.get("predictions_path")
        if not predictions_path or not Path(predictions_path).exists():
            return 0
        try:
            predictions = pd.read_csv(predictions_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("active_learning_predictions_failed: %s", exc)
            return 0
        probability_column = "y_proba" if "y_proba" in predictions.columns else None
        if probability_column is None and "y_proba_1" in predictions.columns:
            probability_column = "y_proba_1"
        if probability_column is None:
            return 0

        probabilities = pd.to_numeric(predictions[probability_column], errors="coerce").to_numpy()
        valid = np.isfinite(probabilities)
        if not valid.any():
            return 0
        uncertainty = 1.0 - np.abs(probabilities - 0.5) * 2.0
        order = np.argsort(-np.nan_to_num(uncertainty, nan=-1.0))[:limit]

        rows: Optional[pd.DataFrame] = None
        test_index: list[int] = []
        prepared_path = state.get("prepared_path")
        if prepared_path and Path(prepared_path).exists():
            try:
                from backend.tabular.preprocessing import PreparedDataset

                dataset = PreparedDataset.load(prepared_path)
                test_index = list(dataset.test_index or [])
                if task.dataset_path and test_index:
                    frame = pd.read_csv(task.dataset_path)
                    rows = frame.iloc[test_index].reset_index(drop=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("active_learning_dataset_failed: %s", exc)

        items: list[dict[str, Any]] = []
        for position in order:
            index = int(position)
            probability = float(probabilities[index])
            predicted = (
                int(predictions["y_pred"].iloc[index])
                if "y_pred" in predictions.columns
                else int(probability >= float(state.get("threshold", 0.5)))
            )
            features: dict[str, Any] = {}
            if rows is not None and index < len(rows):
                record = rows.iloc[index]
                for column, value in record.items():
                    name = str(column)
                    if name.lower().startswith(_EXCLUDED_PREFIXES) or name == task.target_column:
                        continue
                    if pd.isna(value):
                        features[name] = None
                    elif isinstance(value, (np.generic,)):
                        features[name] = _json_value(value.item())
                    else:
                        features[name] = _json_value(value)
            if not features:
                features = {"probability": round(probability, 6), "predicted_label": predicted}
            items.append(
                {
                    "row_index": int(test_index[index]) if index < len(test_index) else index,
                    "features": features,
                    "predicted_label": str(predicted),
                    "probability": round(probability, 6),
                    "uncertainty": round(float(uncertainty[index]), 6),
                }
            )
        added = await repo.add_active_learning_items(session, task.id, items)
        logger.info(
            "active_learning_populated",
            extra={"extra_fields": {"task_id": task.id, "added": added, "candidates": len(items)}},
        )
        return added

    async def pending(
        self, session: AsyncSession, limit: int = 50
    ) -> Sequence[ActiveLearningItem]:
        return await repo.list_active_learning_items(session, status="pending", limit=limit)

    async def confirm(
        self,
        session: AsyncSession,
        item_id: str,
        corrected_label: str,
        reviewer: str,
        comment: str = "",
        user_id: Optional[str] = None,
    ) -> Optional[ActiveLearningItem]:
        return await repo.resolve_active_learning_item(
            session,
            item_id,
            status="confirmed",
            corrected_label=corrected_label,
            reviewer=reviewer,
            comment=comment,
            user_id=user_id,
        )

    async def reject(
        self,
        session: AsyncSession,
        item_id: str,
        reviewer: str,
        comment: str = "",
    ) -> Optional[ActiveLearningItem]:
        return await repo.resolve_active_learning_item(
            session,
            item_id,
            status="rejected",
            corrected_label=None,
            reviewer=reviewer,
            comment=comment,
        )

    async def stats(self, session: AsyncSession) -> dict[str, int]:
        return await repo.active_learning_stats(session)


active_learning = ActiveLearningService()
