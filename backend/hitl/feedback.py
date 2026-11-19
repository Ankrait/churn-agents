"""Обратная связь эксперта: подтверждение прогнозов и пополнение базы знаний."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.data.embeddings import DatasetEmbedder
from backend.db import repositories as repo
from backend.db.models import ActiveLearningItem, FeedbackEntry
from backend.hitl.active_learning import active_learning
from backend.retrieval.service import retrieval_service
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class FeedbackService:
    async def confirm(
        self,
        session: AsyncSession,
        item_id: str,
        corrected_label: str,
        reviewer: str,
        comment: str = "",
        user_id: Optional[str] = None,
        add_to_kb: bool = True,
    ) -> Optional[ActiveLearningItem]:
        item = await active_learning.confirm(
            session,
            item_id,
            corrected_label=corrected_label,
            reviewer=reviewer,
            comment=comment,
            user_id=user_id,
        )
        if item is None:
            return None
        if add_to_kb and str(corrected_label) != str(item.predicted_label):
            feedback = await self._latest_feedback(session, item_id)
            try:
                applied = await self._apply_to_kb(session, item)
                if applied and feedback is not None:
                    await repo.mark_feedback_applied(session, feedback.id)
            except Exception as exc:  # noqa: BLE001 — обратная связь не должна падать
                logger.warning("feedback_kb_apply_failed: %s", exc)
        return item

    async def reject(
        self,
        session: AsyncSession,
        item_id: str,
        reviewer: str,
        comment: str = "",
    ) -> Optional[ActiveLearningItem]:
        return await active_learning.reject(session, item_id, reviewer=reviewer, comment=comment)

    @staticmethod
    async def _latest_feedback(session: AsyncSession, item_id: str) -> Optional[FeedbackEntry]:
        result = await session.execute(
            select(FeedbackEntry)
            .where(FeedbackEntry.item_id == item_id)
            .order_by(FeedbackEntry.created_at.desc())
        )
        return result.scalars().first()

    async def _apply_to_kb(self, session: AsyncSession, item: ActiveLearningItem) -> bool:
        task = await repo.get_task(session, item.task_id)
        if task is None:
            return False
        report: dict[str, Any] = task.result_json or {}
        state: dict[str, Any] = task.state_json or {}
        fingerprint = (state.get("metadata") or {}).get("fingerprint")
        if not fingerprint:
            return False
        embedding: list[float] = []
        if DatasetEmbedder.exists():
            try:
                embedder = DatasetEmbedder.load()
                vector = np.nan_to_num(embedder.transform_one(fingerprint), nan=0.0, posinf=0.0, neginf=0.0)
                embedding = [round(float(value), 6) for value in vector]
            except Exception as exc:  # noqa: BLE001
                logger.warning("feedback_embedding_failed: %s", exc)
        description = (
            f"Экспертная корректировка модели: прогноз {item.predicted_label} "
            f"исправлен на {item.corrected_label}. Задача «{task.title}», "
            f"целевая колонка {task.target_column or 'не задана'}."
        )
        case = {
            "case_id": f"fb-{item.id}",
            "task_type": task.task_type if task.task_type in {"tabular", "timeseries"} else "tabular",
            "problem_type": task.problem_type or "binary_classification",
            "features_json": fingerprint,
            "embedding_json": embedding,
            "best_model": str(report.get("selected_model") or state.get("model_type") or "unknown"),
            "hyperparams_json": report.get("model_params") or {},
            "metrics_json": report.get("metrics") or {},
            "description": description,
            "target_column": task.target_column,
        }
        added = await repo.insert_knowledge_cases(session, [case])
        if added:
            retrieval_service.invalidate()
            logger.info("feedback_case_added", extra={"extra_fields": {"case_id": case["case_id"]}})
        return True


feedback_service = FeedbackService()
