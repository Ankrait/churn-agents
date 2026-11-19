"""Тесты BM25, векторного индекса, RRF и гибридного поиска."""
from __future__ import annotations

import numpy as np

from backend.data.embeddings import DatasetEmbedder, HashingEmbedder, EmbeddingModel
from backend.retrieval.bm25_index import BM25Index, tokenize
from backend.retrieval.hybrid_retriever import (
    HybridRetriever,
    case_payload,
    case_text,
    reciprocal_rank_fusion,
)
from backend.retrieval.vector_index import NumpyVectorIndex

CASES = [
    {
        "case_id": "c1",
        "task_type": "tabular",
        "problem_type": "binary_classification",
        "best_model": "xgboost",
        "hyperparams": {"max_depth": 3},
        "metrics": {"f1": 0.74, "roc_auc": 0.86},
        "description": "Телеком-отток, много пропусков, дисбаланс классов",
        "features": {"num_00_mean": 12.0, "positive_rate": 0.39},
        "embedding": [1.0, 0.0, 0.0],
    },
    {
        "case_id": "c2",
        "task_type": "tabular",
        "problem_type": "binary_classification",
        "best_model": "logistic_regression",
        "hyperparams": {"C": 0.5},
        "metrics": {"f1": 0.65, "roc_auc": 0.78},
        "description": "Банковский отток, интерпретируемая модель",
        "features": {"num_00_mean": 40.0, "positive_rate": 0.12},
        "embedding": [0.0, 1.0, 0.0],
    },
    {
        "case_id": "c3",
        "task_type": "timeseries",
        "problem_type": "forecasting",
        "best_model": "sarima",
        "hyperparams": {"order": [1, 1, 1]},
        "metrics": {"mae": 3.2},
        "description": "Месячные продажи с сезонностью 12",
        "features": {"seasonality": 12},
        "embedding": [],
    },
]


def test_tokenize() -> None:
    assert tokenize("Отток клиентов, F1-score!") == ["отток", "клиентов", "f1", "score"]


def test_bm25_search_and_filter() -> None:
    index = BM25Index().build(
        [(case["case_id"], case_text(case), case_payload(case)) for case in CASES]
    )
    hits = index.search("отток дисбаланс классов", top_k=2)
    assert hits and hits[0].doc_id == "c1"
    filtered = index.search(
        "отток", top_k=5, filter_fn=lambda payload: payload["task_type"] == "timeseries"
    )
    assert all(hit.payload["task_type"] == "timeseries" for hit in filtered)
    assert index.search("") == []
    empty = BM25Index()
    assert len(empty) == 0 and empty.search("x") == []


def test_vector_index_and_hashing_embedder() -> None:
    embedder = HashingEmbedder(dim=32)
    first = embedder.encode(["отток клиентов", "погода"])
    second = embedder.encode(["отток клиентов", "погода"])
    assert np.allclose(first, second)
    records = [
        ("c1", first[0], {"task_type": "tabular"}),
        ("c2", first[1], {"task_type": "timeseries"}),
    ]
    index = NumpyVectorIndex(dim=32).build(records)
    hits = index.search(first[0], top_k=1)
    assert hits[0].doc_id == "c1"
    filtered = index.search(first[0], top_k=5, filters={"task_type": "timeseries"})
    assert [hit.doc_id for hit in filtered] == ["c2"]
    assert NumpyVectorIndex(dim=32).search(first[0]) == []


def test_embedding_model_singleton() -> None:
    model = EmbeddingModel()
    vectors = model.encode(["тест"], normalize=True)
    assert vectors.shape == (1, model.dimension)
    assert model.backend in {"sentence-transformers", "hashing"}


def test_dataset_embedder_roundtrip(tmp_path) -> None:
    fingerprints = [
        {"a": float(index), "b": float(index % 3), "c": 1.0}
        for index in range(10)
    ]
    embedder = DatasetEmbedder(dim=8).fit(fingerprints)
    vector = embedder.transform_one(fingerprints[0])
    assert vector.shape == (8,)
    assert np.all(np.isfinite(vector))
    path = embedder.save(tmp_path / "embedder.joblib")
    loaded = DatasetEmbedder.load(path)
    assert np.allclose(loaded.transform_one(fingerprints[0]), vector)
    assert DatasetEmbedder.exists(path)


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    order = [doc for doc, _ in fused]
    assert order[0] in {"a", "b"}
    assert order.index("a") < order.index("c")
    assert fused[0][1] == max(score for _, score in fused)
    assert reciprocal_rank_fusion([]) == []


def test_hybrid_retriever_modes() -> None:
    retriever = HybridRetriever(cases=CASES, vector_backend="numpy", dim=384)
    assert len(retriever) == 3
    bm25_hits = retriever.search("отток дисбаланс", top_k=2, mode="bm25")
    assert bm25_hits and bm25_hits[0]["case_id"] == "c1"
    vector_hits = retriever.search("банковский отток", top_k=2, mode="vector")
    assert vector_hits
    hybrid_hits = retriever.search(
        "отток", top_k=3, mode="hybrid", filters={"task_type": "tabular"}
    )
    assert hybrid_hits
    assert all(hit["task_type"] == "tabular" for hit in hybrid_hits)
    assert retriever.search("", top_k=3, mode="bm25") == []
