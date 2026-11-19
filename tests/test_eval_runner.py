"""Ablation-оценка: агрегация, парные сравнения и мини-прогон."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backend.db import repositories as repo
from backend.evaluation.runner import (
    EvalConfig,
    _aggregate,
    _paired_comparisons,
    _stratified_subset,
    run_evaluation,
)
from backend.services.pipeline import PipelineError


def _run(mode: str, fraction: float, f1: float, repeat: int = 0, status: str = "completed"):
    return {
        "mode": mode,
        "fraction": fraction,
        "repeat": repeat,
        "status": status,
        "metrics": {"f1": f1, "roc_auc": f1 + 0.1},
        "critic_score": 8.0 if mode == "full" else None,
        "llm_tokens": 10,
        "iterations": 0,
        "latency_seconds": 1.5,
        "stopped_reason": "converged",
    }


def test_stratified_subset_keeps_classes() -> None:
    frame = pd.DataFrame({"churn": [0] * 80 + [1] * 20, "x": range(100)})
    subset = _stratified_subset(frame, 0.2, seed=7, target="churn")
    assert 15 <= len(subset) <= 25
    assert set(subset["churn"]) == {0, 1}
    assert len(_stratified_subset(frame, 1.0, seed=7, target="churn")) == 100


def test_aggregate_and_paired_comparisons() -> None:
    runs = [
        _run("full", 0.1, 0.80),
        _run("full", 0.2, 0.82),
        _run("baseline", 0.1, 0.70),
        _run("baseline", 0.2, 0.71),
        _run("agents_only", 0.1, 0.75, status="failed"),
    ]
    summary = _aggregate(runs)
    assert summary["full"]["runs"] == 2
    assert summary["full"]["success_rate"] == 1.0
    assert summary["agents_only"]["success_rate"] == 0.0
    assert summary["full"]["f1_mean"] == pytest.approx(0.81)
    assert summary["full"]["f1_std"] == pytest.approx(0.01)

    comparisons = _paired_comparisons(runs, reference="full", metric="f1")
    by_mode = {entry["mode"]: entry for entry in comparisons}
    assert set(by_mode) == {"baseline"}
    assert by_mode["baseline"]["n"] == 2
    assert by_mode["baseline"]["mean_diff"] == pytest.approx(0.105)
    assert "t_pvalue" in by_mode["baseline"]


def test_eval_validation_errors() -> None:
    async def _noop() -> None:
        return None

    import asyncio

    async def check() -> None:

        for config in (
            EvalConfig(modes=["unknown"]),
            EvalConfig(modes=[]),
            EvalConfig(data_fractions=[0.0]),
            EvalConfig(repeats=0),
        ):
            with pytest.raises(PipelineError):
                await run_evaluation(config, None, persist=False)  # type: ignore[arg-type]

    asyncio.run(check())


async def test_eval_mini_run(session, small_dataset) -> None:
    config = EvalConfig(
        modes=["baseline", "full"],
        data_fractions=[0.25, 0.5],
        repeats=1,
        seed=42,
        max_rows=400,
        dataset_path=str(small_dataset),
        target_column="churn",
    )
    progress: list[dict] = []
    result = await run_evaluation(config, session, persist=True, progress=progress)
    assert result["run_id"].startswith("run_")
    assert len(result["runs"]) == 4
    assert len(progress) == 4
    assert set(result["summary"]) == {"baseline", "full"}
    assert result["summary"]["baseline"]["runs"] == 2
    assert result["summary"]["baseline"]["f1_mean"] > 0
    comparisons = {entry["mode"]: entry for entry in result["comparisons"]}
    assert "baseline" in comparisons
    assert comparisons["baseline"]["n"] == 2

    artifacts = result["artifacts"]
    for kind in ("json", "csv", "markdown"):
        assert Path(artifacts[kind]).exists()
    payload = json.loads(Path(artifacts["json"]).read_text(encoding="utf-8"))
    assert payload["run_id"] == result["run_id"]
    markdown = Path(artifacts["markdown"]).read_text(encoding="utf-8")
    assert "Ablation-оценка" in markdown
    rows = pd.read_csv(artifacts["csv"])
    assert len(rows) == 4

    stored = await repo.list_evaluation_results(session, limit=50)
    assert any(item.run_id == result["run_id"] for item in stored)
