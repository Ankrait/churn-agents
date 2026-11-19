"""Гибридный retriever: BM25 + текстовые эмбеддинги + отпечаток датасета, RRF."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from backend.core.config import get_settings
from backend.data.embeddings import DatasetEmbedder, EmbeddingModel
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.vector_index import NumpyVectorIndex, build_vector_index
from backend.utils.logging import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """RRF: score(d) = Σ 1 / (k + rank_i(d)), rank с единицы."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def case_payload(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "task_type": case.get("task_type", "tabular"),
        "problem_type": case.get("problem_type"),
        "best_model": case.get("best_model"),
        "hyperparams": case.get("hyperparams", {}),
        "metrics": case.get("metrics", {}),
        "description": case.get("description", ""),
        "target_column": case.get("target_column"),
        "features": case.get("features", {}),
    }


def case_text(case: dict[str, Any]) -> str:
    metrics = case.get("metrics", {})
    metric_text = ", ".join(
        f"{key}={value}" for key, value in metrics.items() if isinstance(value, (int, float))
    )
    features = case.get("features", {})
    profile = ", ".join(
        f"{key}={value}" for key, value in features.items() if isinstance(value, (int, float))
    )
    context = (
        f"Тип задачи: {case.get('task_type', 'tabular')}/{case.get('problem_type')}. "
        f"Лучшая модель: {case.get('best_model')}. "
        f"Метрики: {metric_text}. Профиль данных: {profile}. "
    )
    return context + str(case.get("description", ""))


class HybridRetriever:
    def __init__(
        self,
        cases: list[dict[str, Any]],
        embedder: Optional[DatasetEmbedder] = None,
        text_embedder: Optional[EmbeddingModel] = None,
        vector_backend: str = "faiss",
        dim: Optional[int] = None,
    ):
        self.cases = {case["case_id"]: case for case in cases}
        self.dataset_embedder = embedder
        self.text_embedder = text_embedder or EmbeddingModel()
        self.dim = dim or get_settings().embedding_dim
        self.bm25 = BM25Index().build(
            [(case["case_id"], case_text(case), case_payload(case)) for case in cases]
        )
        records = self._vector_records(cases)
        self.vector_index: NumpyVectorIndex = build_vector_index(
            vector_backend,
            self.dim,
            records,
            qdrant_url=get_settings().qdrant_url,
            collection=get_settings().qdrant_collection,
        )

    def _vector_records(
        self, cases: list[dict[str, Any]]
    ) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
        if not cases:
            return []
        texts = [case_text(case) for case in cases]
        vectors = self.text_embedder.encode(texts, normalize=True)
        return [
            (case["case_id"], vectors[index], case_payload(case))
            for index, case in enumerate(cases)
        ]

    def __len__(self) -> int:
        return len(self.cases)

    def _fingerprint_ranking(
        self,
        query_fingerprint: Optional[dict[str, float]],
        filter_fn,
        limit: int,
    ) -> list[str]:
        if not query_fingerprint or self.dataset_embedder is None:
            return []
        try:
            query_vector = np.asarray(
                self.dataset_embedder.transform_one(query_fingerprint), dtype=float
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("fingerprint_transform_failed: %s", exc)
            return []
        ranked: list[tuple[str, float]] = []
        for case in self.cases.values():
            payload = case_payload(case)
            if filter_fn is not None and not filter_fn(payload):
                continue
            embedding = case.get("embedding") or []
            if not embedding:
                continue
            vector = np.asarray(embedding, dtype=float)
            if vector.shape[0] != query_vector.shape[0]:
                continue
            denominator = float(np.linalg.norm(vector) * np.linalg.norm(query_vector))
            if denominator == 0:
                continue
            similarity = float(np.dot(vector, query_vector) / denominator)
            ranked.append((case["case_id"], similarity))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return [case_id for case_id, _ in ranked[:limit]]

    def search(
        self,
        query_text: str,
        query_vector: Optional[np.ndarray] = None,
        query_fingerprint: Optional[dict[str, float]] = None,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        filters = {key: value for key, value in (filters or {}).items() if value is not None}
        filter_fn = (
            (lambda payload: all(payload.get(k) == v for k, v in filters.items()))
            if filters
            else None
        )
        candidates = max(top_k * 4, 20)
        mode = (mode or "hybrid").lower()
        rankings: list[list[str]] = []
        bm25_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}

        if mode in {"bm25", "hybrid"}:
            bm25_hits = self.bm25.search(query_text, top_k=candidates, filter_fn=filter_fn)
            bm25_scores = {hit.doc_id: hit.score for hit in bm25_hits}
            rankings.append([hit.doc_id for hit in bm25_hits])

        if mode in {"vector", "hybrid"} and len(self.vector_index):
            if query_vector is None:
                query_vector = self.text_embedder.encode([query_text], normalize=True)[0]
            vector_hits = self.vector_index.search(query_vector, top_k=candidates, filters=filters)
            vector_scores = {hit.doc_id: hit.score for hit in vector_hits}
            rankings.append([hit.doc_id for hit in vector_hits])
            if mode == "hybrid":
                fingerprint_ranking = self._fingerprint_ranking(
                    query_fingerprint, filter_fn, candidates
                )
                if fingerprint_ranking:
                    rankings.append(fingerprint_ranking)

        if not rankings:
            return []
        fused = reciprocal_rank_fusion(rankings, k=get_settings().rag_rrf_k)
        results: list[dict[str, Any]] = []
        for doc_id, score in fused[:top_k]:
            case = self.cases.get(doc_id)
            if case is None:
                continue
            results.append(
                {
                    "case_id": doc_id,
                    "rrf_score": round(float(score), 6),
                    "bm25_score": round(float(bm25_scores.get(doc_id, 0.0)), 4),
                    "vector_score": round(float(vector_scores.get(doc_id, 0.0)), 4),
                    "best_model": case.get("best_model"),
                    "hyperparams": case.get("hyperparams", {}),
                    "metrics": case.get("metrics", {}),
                    "description": case.get("description", ""),
                    "problem_type": case.get("problem_type"),
                    "task_type": case.get("task_type"),
                }
            )
        return results

    def stats(self) -> dict[str, Any]:
        return {
            "cases": len(self.cases),
            "bm25_docs": len(self.bm25),
            "vector_docs": len(self.vector_index),
            "vector_backend": self.vector_index.backend,
            "text_embedding_backend": self.text_embedder.backend,
            "text_embedding_dim": self.text_embedder.dimension,
            "fingerprint_embedder": self.dataset_embedder is not None,
        }
