"""Сервис доступа к гибридному RAG-поиску (ленивая сборка индексов)."""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.data.embeddings import DatasetEmbedder
from backend.db import repositories as repo
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class RetrievalService:
    def __init__(self) -> None:
        self._retriever: Optional[HybridRetriever] = None
        self._lock = asyncio.Lock()

    @property
    def retriever(self) -> Optional[HybridRetriever]:
        return self._retriever

    async def ensure(self, session: AsyncSession) -> Optional[HybridRetriever]:
        if self._retriever is not None:
            return self._retriever
        async with self._lock:
            if self._retriever is not None:
                return self._retriever
            rows = await repo.fetch_knowledge_cases(session)
            if not rows:
                logger.info("rag_knowledge_base_empty")
                return None
            cases = [
                {
                    "case_id": row.case_id,
                    "task_type": row.task_type,
                    "problem_type": row.problem_type,
                    "features": row.features_json or {},
                    "embedding": row.embedding_json or [],
                    "best_model": row.best_model,
                    "hyperparams": row.hyperparams_json or {},
                    "metrics": row.metrics_json or {},
                    "description": row.description,
                    "target_column": row.target_column,
                }
                for row in rows
            ]
            embedder: Optional[DatasetEmbedder] = None
            if DatasetEmbedder.exists():
                try:
                    embedder = DatasetEmbedder.load()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("embedder_load_failed: %s", exc)
            settings = get_settings()
            self._retriever = HybridRetriever(
                cases=cases,
                embedder=embedder,
                vector_backend=settings.vector_backend,
                dim=settings.embedding_dim,
            )
            logger.info(
                "rag_index_built",
                extra={"extra_fields": self._retriever.stats()},
            )
            return self._retriever

    async def search(
        self,
        session: AsyncSession,
        fingerprint: dict[str, float],
        query_text: str,
        task_type: str = "tabular",
        problem_type: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        retriever = await self.ensure(session)
        if retriever is None:
            return []
        k = top_k or get_settings().rag_top_k
        return retriever.search(
            query_text=query_text,
            query_fingerprint=fingerprint,
            top_k=k,
            filters={"task_type": task_type, "problem_type": problem_type},
            mode=mode,
        )

    def invalidate(self) -> None:
        self._retriever = None
        logger.info("rag_index_invalidated")

    async def stats(self, session: AsyncSession) -> dict[str, Any]:
        retriever = await self.ensure(session)
        if retriever is None:
            return {"cases": 0, "vector_backend": get_settings().vector_backend}
        return retriever.stats()


retrieval_service = RetrievalService()
