"""Проверки глоссария и базы знаний."""
from __future__ import annotations

from backend.data.glossary_data import glossary_entries
from backend.data.knowledge_base import generate_knowledge_cases, knowledge_stats


def test_glossary_has_required_volume_and_unique_terms() -> None:
    entries = glossary_entries()
    assert len(entries) >= 500
    terms = [entry["term"].strip().lower() for entry in entries]
    assert len(terms) == len(set(terms))
    categories = {entry["category"] for entry in entries}
    assert len(categories) >= 10
    for entry in entries:
        assert entry["term"] and entry["definition"]
        assert len(entry["definition"]) >= 10


def test_knowledge_base_volume_and_structure() -> None:
    cases = generate_knowledge_cases(count=1200, seed=42)
    assert len(cases) == 1200
    ids = [case["case_id"] for case in cases]
    assert len(ids) == len(set(ids))
    stats = knowledge_stats(cases)
    assert stats["task_types"]["tabular"] >= 900
    assert stats["task_types"]["timeseries"] >= 100
    models = set(stats["models"])
    assert {
        "fit_logistic_regression",
        "fit_random_forest",
        "fit_tabular_xgboost",
    } <= models
    for case in cases[:50]:
        assert case["task_type"] in {"tabular", "timeseries"}
        assert case["best_model"]
        assert isinstance(case["metrics_json"], dict) and case["metrics_json"]
        assert isinstance(case["hyperparams_json"], dict)
        assert isinstance(case["features_json"], dict)
        assert case["description"]
    assert "признаков:" in cases[0]["description"]
    assert "пропуски:" in cases[0]["description"]


def test_knowledge_base_deterministic() -> None:
    first = generate_knowledge_cases(count=30, seed=11)
    second = generate_knowledge_cases(count=30, seed=11)
    assert first == second
    third = generate_knowledge_cases(count=30, seed=12)
    assert first != third


def test_tabular_fingerprints_have_expected_schema() -> None:
    cases = [
        case
        for case in generate_knowledge_cases(count=40, seed=3)
        if case["task_type"] == "tabular"
    ]
    feature_keys = set(cases[0]["features_json"].keys())
    assert len(feature_keys) == 160
    assert sum(key.startswith("num_") for key in feature_keys) == 132
    assert sum(key.startswith("cat_") for key in feature_keys) == 18
    for case in cases:
        assert set(case["features_json"].keys()) == feature_keys
        assert all(isinstance(value, float) for value in case["features_json"].values())
