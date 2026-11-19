"""Tool Calling, разбор ответа Critic и внутренние правила Supervisor."""
from __future__ import annotations

import pytest

from backend.agents.critic import _extract_json_spans, parse_critic_response
from backend.agents.supervisor import Supervisor
from backend.core.llm.tools import ToolContext, ToolExecutionError, tool_registry
from backend.core.models import ForecastState
from backend.data.datasets import DatasetStore
from backend.tabular.preprocessing import prepare_tabular


def _state(**kwargs) -> ForecastState:
    payload = {"task_id": "task_test", "series_id": "series_test"}
    payload.update(kwargs)
    return ForecastState(**payload)


def test_registry_availability_and_schemas() -> None:
    tabular = tool_registry.available("tabular", "binary_classification")
    names = {tool.name for tool in tabular}
    assert {"fit_logistic_regression", "fit_random_forest", "fit_tabular_xgboost"} <= names
    regression = {tool.name for tool in tool_registry.available("tabular", "regression")}
    assert "fit_logistic_regression" not in regression
    timeseries = {tool.name for tool in tool_registry.available("timeseries", "forecasting")}
    assert {"fit_sarima", "fit_ets", "fit_ts_xgboost"} == timeseries
    schema = tool_registry.schemas("tabular", "binary_classification")[0]
    assert schema["type"] == "function"
    assert schema["function"]["name"]
    assert "fit_sarima" in tool_registry.prompt_catalog("timeseries")
    assert tool_registry.get("unknown") is None


async def test_tool_execute_valid_and_invalid(small_dataset) -> None:
    dataset = prepare_tabular(small_dataset, target_column="churn", dataset_id="tool_test")
    DatasetStore.put(dataset)
    context = ToolContext(
        dataset_id="tool_test",
        task_type="tabular",
        problem_type="binary_classification",
        save_artifacts=False,
    )
    result = await tool_registry.execute("fit_logistic_regression", {}, context)
    assert result.tool == "fit_logistic_regression"
    assert result.metrics["f1"] > 0

    with pytest.raises(ToolExecutionError):
        await tool_registry.execute("fit_unknown", {}, context)
    with pytest.raises(ToolExecutionError):
        await tool_registry.execute("fit_logistic_regression", {"C": -1}, context)
    with pytest.raises(ToolExecutionError):
        await tool_registry.execute(
            "fit_sarima", {}, ToolContext(dataset_id="x", task_type="tabular")
        )


def test_registry_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        tool_registry.register(tool_registry.all()[0])


def test_critic_json_extraction() -> None:
    text = (
        "Рассуждение.\n"
        '{"score": 8.1, "quality": 8.5, "reasoning": "OK {внутри}", "suggestions": []}\n'
        'tail {"score": 3.0}'
    )
    spans = _extract_json_spans(text)
    assert len(spans) == 2
    parsed = parse_critic_response(text)
    assert parsed is not None and parsed["score"] == 3.0
    assert parse_critic_response('score: 6.5') is not None
    assert parse_critic_response("без чисел") is None


def test_adaptive_budget() -> None:
    supervisor = Supervisor()
    assert supervisor._adaptive_budget(_state(critic_score=None)) == 3
    assert supervisor._adaptive_budget(_state(critic_score=2.0)) == 3
    assert supervisor._adaptive_budget(_state(critic_score=5.5)) == 2
    assert (
        supervisor._adaptive_budget(
            _state(critic_score=8.0, validation_passed=True, critic_suggestions=[])
        )
        == 0
    )
    assert (
        supervisor._adaptive_budget(
            _state(critic_score=8.0, validation_passed=True, critic_suggestions=["x"])
        )
        == 1
    )
    assert (
        supervisor._adaptive_budget(_state(critic_score=8.0, validation_passed=False))
        == 1
    )


def test_improvement_and_final_rules() -> None:
    supervisor = Supervisor()
    base = _state(
        metrics={"f1": 0.7, "roc_auc": 0.8},
        validation_passed=True,
        critic_score=7.5,
    )
    assert supervisor._compute_final(base) is True
    worse = _state(
        metrics={"f1": 0.5, "roc_auc": 0.6},
        validation_passed=True,
        critic_score=5.0,
    )
    assert supervisor._is_improvement(supervisor._quality(base), True, worse) is False
    better = _state(
        metrics={"f1": 0.8, "roc_auc": 0.9},
        validation_passed=True,
        critic_score=8.5,
    )
    assert supervisor._is_improvement(supervisor._quality(base), True, better) is True
    invalid = _state(
        metrics={"f1": 0.9, "roc_auc": 0.9},
        validation_passed=False,
        critic_score=9.0,
    )
    assert supervisor._is_improvement(supervisor._quality(base), True, invalid) is False
    failed = _state(validation_passed=True, critic_failed=True)
    assert supervisor._compute_final(failed) is False
    assert supervisor._is_improvement(0.0, True, failed) is False


def test_snapshot_restore_and_best() -> None:
    supervisor = Supervisor()
    state = _state(
        model_type="logistic",
        metrics={"f1": 0.7},
        validation_passed=True,
        critic_score=8.0,
        metadata={"a": 1},
    )
    snapshot = supervisor._snapshot(state)
    state.model_type = "xgboost"
    state.metrics = {"f1": 0.9}
    state.metadata["a"] = 2
    state.reasoning_log.append({"agent": "x"})
    supervisor._restore(state, snapshot)
    assert state.model_type == "logistic"
    assert state.metadata == {"a": 1}
    assert state.reasoning_log == [{"agent": "x"}]

    supervisor._remember_best(state)
    state.metrics = {"f1": 0.1}
    supervisor._remember_best(state)
    supervisor._restore_best(state)
    assert state.metrics == {"f1": 0.7}
    state.best_result = None
    supervisor._restore_best(state)
