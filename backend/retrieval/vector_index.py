"""Векторный поиск: FAISS (локально), Qdrant (прод) или NumPy-fallback."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from backend.utils.logging import get_logger

logger = get_logger(__name__)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _matches(payload: dict[str, Any], filters: Optional[dict[str, Any]]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None:
            continue
        actual = payload.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


@dataclass
class VectorHit:
    doc_id: str
    score: float
    payload: dict[str, Any]


class NumpyVectorIndex:
    backend = "numpy"

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.ids: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self.matrix = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def build(self, records: list[tuple[str, np.ndarray, dict[str, Any]]]) -> "NumpyVectorIndex":
        if not records:
            self.ids, self.payloads = [], []
            self.matrix = np.zeros((0, self.dim), dtype=np.float32)
            return self
        self.ids = [record[0] for record in records]
        self.payloads = [record[2] for record in records]
        vectors = np.vstack([np.asarray(record[1], dtype=np.float32) for record in records])
        if vectors.shape[1] < self.dim:
            pad = np.zeros((vectors.shape[0], self.dim - vectors.shape[1]), dtype=np.float32)
            vectors = np.hstack([vectors, pad])
        vectors = _normalize(vectors[:, : self.dim])
        self.matrix = vectors
        return self

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[VectorHit]:
        if not self.ids:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] < self.dim:
            q = np.pad(q, (0, self.dim - q.shape[0]))
        q = q[: self.dim]
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        scores = self.matrix @ (q / norm)
        ranked = np.argsort(-scores)
        hits: list[VectorHit] = []
        for idx in ranked:
            payload = self.payloads[int(idx)]
            if not _matches(payload, filters):
                continue
            hits.append(VectorHit(doc_id=self.ids[int(idx)], score=float(scores[int(idx)]), payload=payload))
            if len(hits) >= top_k:
                break
        return hits


class FaissVectorIndex(NumpyVectorIndex):
    """FAISS IndexFlatIP; метаданные фильтруются после поиска."""

    backend = "faiss"

    def __init__(self, dim: int = 128):
        super().__init__(dim)
        self._index: Any = None
        self._id_map: list[str] = []

    def build(self, records: list[tuple[str, np.ndarray, dict[str, Any]]]) -> "FaissVectorIndex":
        super().build(records)
        try:
            import faiss

            index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))
            if len(self.ids):
                ids = np.arange(len(self.ids), dtype=np.int64)
                index.add_with_ids(self.matrix, ids)
            self._index = index
            self._id_map = list(self.ids)
            logger.info(
                "faiss_index_built",
                extra={"extra_fields": {"vectors": len(self.ids), "dim": self.dim}},
            )
        except Exception as exc:  # noqa: BLE001 — мягкий fallback на NumPy
            logger.warning("faiss_unavailable_fallback_numpy: %s", exc)
            self._index = None
        return self

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[VectorHit]:
        if self._index is None or not self.ids:
            return super().search(query, top_k, filters)
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] < self.dim:
            q = np.pad(q, (0, self.dim - q.shape[0]))
        q = q[: self.dim]
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        q = (q / norm).reshape(1, -1)
        search_k = min(len(self.ids), max(top_k * 8, top_k))
        scores, indices = self._index.search(q, search_k)
        hits: list[VectorHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            payload = self.payloads[int(idx)]
            if not _matches(payload, filters):
                continue
            hits.append(
                VectorHit(doc_id=self.ids[int(idx)], score=float(score), payload=payload)
            )
            if len(hits) >= top_k:
                break
        if len(hits) < top_k:
            # Добираем отфильтрованные результаты полным перебором
            remaining = top_k - len(hits)
            seen = {hit.doc_id for hit in hits}
            for hit in super().search(query[0], top_k * 4, filters):
                if hit.doc_id not in seen:
                    hits.append(hit)
                    if len(hits) >= top_k:
                        break
            del remaining
        return hits


class QdrantVectorIndex(NumpyVectorIndex):
    """Qdrant-адаптер (локальный in-memory или удалённый сервер)."""

    backend = "qdrant"

    def __init__(self, dim: int = 128, url: str = "http://localhost:6333", collection: str = "mfl_cases"):
        super().__init__(dim)
        self.url = url
        self.collection = collection
        self._client: Any = None
        self._uid_by_doc: dict[str, int] = {}
        self._doc_by_uid: dict[int, str] = {}

    def build(self, records: list[tuple[str, np.ndarray, dict[str, Any]]]) -> "QdrantVectorIndex":
        super().build(records)
        try:
            from qdrant_client import QdrantClient

            client = QdrantClient(url=self.url, timeout=5)
            client.recreate_collection(
                collection_name=self.collection,
                vectors_config={"size": self.dim, "distance": "Cosine"},
            )
            points = []
            for i, (doc_id, vector, payload) in enumerate(records):
                uid = i + 1
                self._uid_by_doc[doc_id] = uid
                self._doc_by_uid[uid] = doc_id
                vec = np.asarray(vector, dtype=float).reshape(-1)[: self.dim]
                if vec.shape[0] < self.dim:
                    vec = np.pad(vec, (0, self.dim - vec.shape[0]))
                points.append({"id": uid, "vector": vec.tolist(), "payload": payload})
            if points:
                client.upsert(collection_name=self.collection, points=points)
            self._client = client
        except Exception as exc:  # noqa: BLE001
            logger.warning("qdrant_unavailable_fallback_numpy: %s", exc)
            self._client = None
        return self

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[VectorHit]:
        if self._client is None:
            return super().search(query, top_k, filters)
        try:
            qdrant_filter = None
            if filters:
                from qdrant_client.models import FieldCondition, Filter, MatchValue

                conditions = [
                    FieldCondition(key=key, match=MatchValue(value=value))
                    for key, value in filters.items()
                    if value is not None and not isinstance(value, (list, tuple, set))
                ]
                qdrant_filter = Filter(must=conditions) if conditions else None
            result = self._client.search(
                collection_name=self.collection,
                query_vector=np.asarray(query, dtype=float).reshape(-1)[: self.dim].tolist(),
                limit=top_k,
                query_filter=qdrant_filter,
            )
            return [
                VectorHit(doc_id=self._doc_by_uid.get(int(point.id), str(point.id)), score=float(point.score), payload=point.payload or {})
                for point in result
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("qdrant_search_failed: %s", exc)
            return super().search(query, top_k, filters)


def build_vector_index(
    backend: str,
    dim: int,
    records: list[tuple[str, np.ndarray, dict[str, Any]]],
    qdrant_url: str = "http://localhost:6333",
    collection: str = "mfl_cases",
) -> NumpyVectorIndex:
    backend = (backend or "faiss").lower()
    index: NumpyVectorIndex
    if backend == "qdrant":
        index = QdrantVectorIndex(dim=dim, url=qdrant_url, collection=collection)
    elif backend == "numpy":
        index = NumpyVectorIndex(dim=dim)
    else:
        index = FaissVectorIndex(dim=dim)
    return index.build(records)
