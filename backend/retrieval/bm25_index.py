"""Лексический поиск BM25 по описаниям кейсов."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None  # type: ignore[assignment]

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text or "")]


@dataclass
class RetrievedDoc:
    doc_id: str
    score: float
    text: str
    payload: dict[str, Any] = field(default_factory=dict)


class _FallbackBM25:
    """Минимальная реализация BM25 на случай отсутствия rank_bm25."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.doc_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        df: dict[str, int] = {}
        for doc in corpus:
            freqs: dict[str, int] = {}
            for token in doc:
                freqs[token] = freqs.get(token, 0) + 1
            self.doc_freqs.append(freqs)
            for token in freqs:
                df[token] = df.get(token, 0) + 1
        n = len(corpus)
        self.idf = {token: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for token, freq in df.items()}

    def get_scores(self, query: list[str]) -> list[float]:
        scores: list[float] = []
        for i, freqs in enumerate(self.doc_freqs):
            score = 0.0
            for token in query:
                if token not in freqs:
                    continue
                tf = freqs[token]
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / max(self.avgdl, 1e-9))
                score += self.idf.get(token, 0.0) * tf * (self.k1 + 1) / denom
            scores.append(score)
        return scores


class BM25Index:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self._bm25: Any = None

    def build(self, documents: list[tuple[str, str, dict[str, Any]]]) -> "BM25Index":
        self.ids = [doc[0] for doc in documents]
        self.texts = [doc[1] for doc in documents]
        self.payloads = [doc[2] for doc in documents]
        corpus = [tokenize(text) for text in self.texts]
        if not corpus:
            self._bm25 = None
        elif BM25Okapi is not None:
            corpus = [doc if doc else [""] for doc in corpus]
            self._bm25 = BM25Okapi(corpus)
        else:  # pragma: no cover
            self._bm25 = _FallbackBM25(corpus)
        return self

    def __len__(self) -> int:
        return len(self.ids)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    ) -> list[RetrievedDoc]:
        if self._bm25 is None or not self.ids:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[RetrievedDoc] = []
        for idx in ranked:
            if scores[idx] <= 0:
                continue
            payload = self.payloads[idx]
            if filter_fn is not None and not filter_fn(payload):
                continue
            results.append(
                RetrievedDoc(doc_id=self.ids[idx], score=float(scores[idx]), text=self.texts[idx], payload=payload)
            )
            if len(results) >= top_k:
                break
        return results
