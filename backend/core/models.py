"""Строго типизированные Pydantic-модели домена и состояния агентов."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

TaskType = Literal["timeseries", "tabular"]
ProblemType = Literal["binary_classification", "multiclass_classification", "regression", "forecasting"]


class ToolCall(BaseModel):
    """Результат Tool Calling: имя инструмента и его аргументы."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reasoning: Optional[str] = None
    fallback_used: bool = False


class ToolResult(BaseModel):
    """Результат выполнения инструмента реестра."""

    model_config = ConfigDict(protected_namespaces=())

    tool: str
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    predictions_path: Optional[str] = None
    model_path: Optional[str] = None
    feature_importance: list[dict[str, Any]] = Field(default_factory=list)
    threshold: float = 0.5
    fit_seconds: float = 0.0
    artifacts: dict[str, Any] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None


class ForecastState(BaseModel):
    """Состояние задачи. Между агентами передаётся по ссылке (task_id + пути),
    а не как тяжёлый DataFrame."""

    model_config = ConfigDict(protected_namespaces=(), extra="allow")

    # Идентификация
    task_id: str
    series_id: str
    task_kind: Literal["forecast", "evaluate"] = "forecast"

    # Параметры задачи
    horizon: int = 1
    freq: Optional[str] = None
    task_type: TaskType = "tabular"
    metadata: dict[str, Any] = Field(default_factory=dict)
    target_column: Optional[str] = None
    problem_type: Optional[ProblemType] = None

    # Данные (только пути/идентификаторы, без DataFrame)
    dataset_path: Optional[str] = None
    prepared_path: Optional[str] = None

    # Выбор модели и артефакты
    model_type: Optional[str] = None
    model_params: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None
    predictions_path: Optional[str] = None
    metrics: Optional[dict[str, Any]] = None
    feature_importance: Optional[list[dict[str, Any]]] = None
    threshold: float = 0.5

    # Диагностика
    diagnostics: Optional[dict[str, Any]] = None
    validation_passed: bool = False
    validation_issues: list[str] = Field(default_factory=list)

    # Critic (0–10, как в методичке IIRSI)
    critic_score: Optional[float] = None
    critic_quality: Optional[float] = None
    critic_robustness: Optional[float] = None
    critic_interpretability: Optional[float] = None
    critic_reasoning: Optional[str] = None
    critic_suggestions: list[str] = Field(default_factory=list)
    critic_action: Optional[str] = None
    critic_passed: bool = False
    critic_failed: bool = False

    # Editor / Supervisor
    editor_changed: bool = False
    editor_failed: bool = False
    editor_rolled_back: bool = False
    editor_iterations: int = 0
    editor_original_params: Optional[dict[str, Any]] = None
    iteration: int = 0
    max_iterations: int = 3
    use_critic: bool = True
    use_editor: bool = True
    budget: int = 0
    iterations: int = 0
    initial_score: Optional[float] = None
    final_score: Optional[float] = None
    stopped_reason: Optional[str] = None
    reasoning_log: list[dict[str, Any]] = Field(default_factory=list)
    log_id: Optional[str] = None
    eval_mode: str = "full"

    # Управление RAG/глоссарием в рамках ablation-режима
    use_kb: bool = True
    retrieval_mode: str = "hybrid"
    use_glossary: bool = True

    # HITL
    hitl_requested: bool = False
    hitl_reason: Optional[str] = None
    hitl_resolution: Optional[dict[str, Any]] = None
    allow_hitl: bool = True

    # RAG / LLM
    rag_context: list[dict[str, Any]] = Field(default_factory=list)
    selector_reasoning: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_tokens: int = 0

    # Итог
    best_result: Optional[dict[str, Any]] = None
    final_report: Optional[dict[str, Any]] = None
    status: str = "pending"
    error: Optional[str] = None


class DatasetSummary(BaseModel):
    task_type: TaskType = "tabular"
    problem_type: ProblemType = "binary_classification"
    rows: int = 0
    features: int = 0
    numeric_features: int = 0
    categorical_features: int = 0
    missing_rate: float = 0.0
    target_column: Optional[str] = None
    target_distribution: dict[str, Any] = Field(default_factory=dict)
    class_balance: Optional[dict[str, Any]] = None
    top_correlations: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvalRequest(BaseModel):
    num_series: int = 10
    horizons: list[int] = Field(default_factory=lambda: [1])
    data_fractions: list[float] = Field(default_factory=lambda: [0.1, 0.2, 0.5, 1.0])
    modes: list[str] = Field(default_factory=lambda: ["baseline", "rag", "agents"])
    dataset_path: Optional[str] = None
    seed: int = 42


class CaseRecord(BaseModel):
    case_id: str
    task_type: TaskType = "tabular"
    problem_type: Optional[ProblemType] = "binary_classification"
    features: dict[str, Any] = Field(default_factory=dict)
    best_model: str
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    target_column: Optional[str] = None

    def contextual_text(self) -> str:
        ctx = (
            f"Тип задачи: {self.task_type}/{self.problem_type}. "
            f"Лучшая модель: {self.best_model}. "
            f"Метрики: {self.metrics}. "
        )
        return ctx + self.description
