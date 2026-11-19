"""Подготовка данных, обучение, инференс и ансамбль."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.services.ensemble import EnsembleError, run_ensemble
from backend.services.inference import (
    InferenceError,
    load_artifact,
    predict_file,
    predict_frame,
    predict_records,
)
from backend.tabular.preprocessing import PreparedDataset, prepare_tabular
from backend.tabular.training import build_estimator, fit_and_evaluate, predict


@pytest.fixture(scope="module")
def prepared(small_dataset):
    return prepare_tabular(small_dataset, target_column="churn", dataset_id="test_churn")


def test_prepare_tabular_structure(prepared: PreparedDataset) -> None:
    assert prepared.target_column == "churn"
    assert prepared.problem_type == "binary_classification"
    assert len(prepared.y_train) > len(prepared.y_test) > 0
    assert prepared.class_names == ["0", "1"]
    assert prepared.test_index
    assert prepared.summary["rows"] > 0
    assert prepared.fingerprint
    path = prepared.save()
    loaded = PreparedDataset.load(path)
    assert loaded.target_column == "churn"
    assert np.array_equal(loaded.y_test, prepared.y_test)


def test_logistic_training_and_prediction(prepared: PreparedDataset) -> None:
    result = fit_and_evaluate(prepared, "fit_logistic_regression", {}, artifact_tag="test")
    assert result.model_path and result.predictions_path
    assert 0.0 <= result.metrics["f1"] <= 1.0
    assert "overfit_gap" in result.metrics
    assert result.feature_importance

    model = build_estimator("fit_logistic_regression", {}, prepared.problem_type)
    model.fit(prepared.X_train, prepared.y_train)
    y_pred, y_proba = predict(model, prepared.X_test, prepared.problem_type, 0.5)
    assert len(y_pred) == len(prepared.y_test)
    assert y_proba is not None and 0.0 <= float(np.min(y_proba)) <= 1.0


def test_unknown_tool_and_bad_threshold(prepared: PreparedDataset) -> None:
    with pytest.raises(Exception):
        fit_and_evaluate(prepared, "fit_dummy", {})
    with pytest.raises(Exception):
        fit_and_evaluate(prepared, "fit_logistic_regression", {"threshold": 1.5}, save_artifacts=False)


def test_inference_from_artifact(prepared: PreparedDataset, small_dataset) -> None:
    result = fit_and_evaluate(prepared, "fit_logistic_regression", {}, artifact_tag="infer")
    artifact = load_artifact(result.model_path)
    assert artifact["problem_type"] == "binary_classification"
    frame = pd.read_csv(small_dataset).drop(columns=["churn"]).head(5)
    predictions = predict_frame(artifact, frame)
    assert len(predictions) == 5
    assert all("prediction" in item for item in predictions)

    records = frame.to_dict(orient="records")
    by_records = predict_records(result.model_path, records)
    assert len(by_records) == 5
    by_file = predict_file(result.model_path, small_dataset)
    assert len(by_file) == len(pd.read_csv(small_dataset))
    assert predict_frame(artifact, frame.iloc[0:0]) == []
    assert predict_records(result.model_path, []) == []


def test_inference_errors(prepared: PreparedDataset, tmp_path) -> None:
    result = fit_and_evaluate(prepared, "fit_logistic_regression", {}, artifact_tag="infer_err")
    artifact = load_artifact(result.model_path)
    with pytest.raises(InferenceError):
        predict_frame(artifact, pd.DataFrame([{"only_one": 1}]))
    with pytest.raises(InferenceError):
        load_artifact(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.txt"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(InferenceError):
        predict_file(result.model_path, bad)


def test_ensemble_on_prepared(prepared: PreparedDataset) -> None:
    result = run_ensemble(
        prepared_path=str(prepared.save()),
        tools=["fit_logistic_regression", "fit_random_forest"],
    )
    assert result["problem_type"] == "binary_classification"
    assert len(result["members"]) == 2
    assert result["winner"] in {"fit_logistic_regression", "fit_random_forest"}
    assert 0.0 <= result["ensemble_metrics"]["f1"] <= 1.0
    assert len(result["predictions"]) <= 50


def test_ensemble_errors(tmp_path) -> None:
    with pytest.raises(EnsembleError):
        run_ensemble()
    with pytest.raises(EnsembleError):
        run_ensemble(dataset_path=str(tmp_path / "missing.csv"))


def test_regression_pipeline(tmp_path) -> None:
    rng = np.random.default_rng(4)
    rows = 300
    frame = pd.DataFrame(
        {
            "area": rng.uniform(30, 200, rows),
            "rooms": rng.integers(1, 6, rows),
            "floor": rng.integers(1, 20, rows),
            "district": rng.choice(["центр", "спальный", "пригород"], rows),
            "price": 0.0,
        }
    )
    frame["price"] = (
        20 * frame["area"] + 150 * frame["rooms"] + frame["floor"] * 3
        + rng.normal(0, 50, rows)
    )
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False)
    dataset = prepare_tabular(path, target_column="price", dataset_id="reg_test")
    assert dataset.problem_type == "regression"
    result = fit_and_evaluate(dataset, "fit_random_forest", {}, artifact_tag="reg")
    assert result.metrics["rmse"] > 0
    assert "mae" in result.metrics
    ensemble = run_ensemble(prepared_path=str(dataset.save()))
    assert ensemble["problem_type"] == "regression"
    assert ensemble["ensemble_metrics"]["rmse"] > 0
