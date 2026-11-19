"""Pydantic-схемы HTTP API."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.core.constants import EVAL_MODES, PROBLEM_TYPES, TASK_TYPES
from backend.core.models import ProblemType, TaskType


# ── Аутентификация ────────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    username: str = Field(min_length=3, max_length=100)
    password: str = Field(min_length=8, max_length=72)

    @field_validator("email")
    @classmethod
    def _email_shape(cls, value: str) -> str:
        value = value.strip().lower()
        if "@" not in value or "." not in value.rsplit("@", 1)[-1]:
            raise ValueError("Некорректный адрес электронной почты")
        return value


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: "UserOut"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    username: str
    role: str
    is_active: bool = True


# ── Прогнозирование ───────────────────────────────────────────────────────────
class ForecastRequest(BaseModel):
    dataset_path: str = Field(description="Путь к CSV/XLSX/Parquet внутри data/")
    target_column: Optional[str] = None
    task_type: TaskType = "tabular"
    problem_type: Optional[ProblemType] = None
    title: str = ""
    eval_mode: str = "full"
    horizon: int = Field(default=1, ge=1, le=90)
    freq: Optional[str] = None
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    allow_hitl: bool = True
    allow_active_learning: bool = True
    force: bool = False
    async_mode: bool = False

    @field_validator("eval_mode")
    @classmethod
    def _known_mode(cls, value: str) -> str:
        if value not in EVAL_MODES:
            raise ValueError(
                f"Неизвестный режим '{value}'. Доступно: {', '.join(EVAL_MODES)}"
            )
        return value

    @field_validator("task_type")
    @classmethod
    def _known_task_type(cls, value: str) -> str:
        if value not in TASK_TYPES:
            raise ValueError(f"task_type должен быть одним из: {', '.join(TASK_TYPES)}")
        return value

    @field_validator("problem_type")
    @classmethod
    def _known_problem_type(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and value not in PROBLEM_TYPES:
            raise ValueError(
                f"problem_type должен быть одним из: {', '.join(PROBLEM_TYPES)}"
            )
        return value


class StateSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    task_id: str
    status: str
    model_type: Optional[str] = None
    metrics: Optional[dict[str, Any]] = None
    critic_score: Optional[float] = None
    critic_passed: bool = False
    critic_failed: bool = False
    validation_passed: bool = False
    validation_issues: list[str] = Field(default_factory=list)
    editor_changed: bool = False
    editor_rolled_back: bool = False
    iterations: int = 0
    budget: int = 0
    stopped_reason: Optional[str] = None
    eval_mode: str = "full"
    hitl_requested: bool = False
    hitl_reason: Optional[str] = None
    error: Optional[str] = None


class ForecastResponse(BaseModel):
    task_id: str
    status: str
    cached: bool = False
    state: StateSummary
    report: Optional[dict[str, Any]] = None
    reasoning_log: list[dict[str, Any]] = Field(default_factory=list)
    rag_context: list[dict[str, Any]] = Field(default_factory=list)
    queued: bool = False


class TaskOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    title: str
    status: str
    task_type: str
    problem_type: Optional[str] = None
    target_column: Optional[str] = None
    dataset_path: Optional[str] = None
    error: Optional[str] = None
    created_at: Any = None
    updated_at: Any = None


class TaskDetail(TaskOut):
    report: Optional[dict[str, Any]] = None
    reasoning_log: list[dict[str, Any]] = Field(default_factory=list)


class TaskListResponse(BaseModel):
    items: list[TaskOut]
    total: int


# ── Инференс по артефакту ─────────────────────────────────────────────────────
class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_path: str
    records: Optional[list[dict[str, Any]]] = None
    batch_path: Optional[str] = None
    threshold: Optional[float] = Field(default=None, gt=0.0, lt=1.0)


class PredictionOut(BaseModel):
    probability: Optional[float] = None
    prediction: Optional[str] = None
    prediction_value: Optional[float] = None
    threshold: Optional[float] = None
    probabilities: Optional[dict[str, float]] = None


class BatchPredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_path: str
    count: int
    predictions: list[dict[str, Any]]


class EnsembleRequest(BaseModel):
    prepared_path: Optional[str] = None
    dataset_path: Optional[str] = None
    target_column: Optional[str] = None
    tools: Optional[list[str]] = None
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)


# ── HITL ──────────────────────────────────────────────────────────────────────
class HitlResolveRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    action: Literal["accept", "change_model", "change_threshold", "retry"] = "accept"
    model_type: Optional[str] = None
    threshold: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    comment: str = ""


class ActiveLearningConfirmRequest(BaseModel):
    corrected_label: str
    comment: str = ""
    add_to_kb: bool = True


class ActiveLearningRejectRequest(BaseModel):
    comment: str = ""


class ActiveLearningItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    row_index: int
    features: dict[str, Any] = Field(default_factory=dict)
    predicted_label: Optional[str] = None
    probability: Optional[float] = None
    uncertainty: float = 0.0
    status: str
    corrected_label: Optional[str] = None
    reviewer: Optional[str] = None
    created_at: Any = None
    resolved_at: Any = None


# ── Оценка ────────────────────────────────────────────────────────────────────
class EvalRunRequest(BaseModel):
    modes: list[str] = Field(default_factory=lambda: ["baseline", "rag_hybrid", "full"])
    data_fractions: list[float] = Field(default_factory=lambda: [0.1, 0.2, 0.5, 1.0])
    repeats: int = Field(default=1, ge=1, le=10)
    seed: int = 42
    max_rows: Optional[int] = Field(default=None, ge=100)
    dataset_path: Optional[str] = None
    target_column: Optional[str] = None

    @field_validator("modes")
    @classmethod
    def _modes_known(cls, values: list[str]) -> list[str]:
        unknown = [value for value in values if value not in EVAL_MODES]
        if unknown:
            raise ValueError(f"Неизвестные режимы: {', '.join(unknown)}")
        return values

    @field_validator("data_fractions")
    @classmethod
    def _fractions_valid(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("Нужна хотя бы одна доля данных")
        for value in values:
            if not 0.0 < value <= 1.0:
                raise ValueError("Доли данных должны быть в интервале (0, 1]")
        return values


# ── Администрирование ─────────────────────────────────────────────────────────
class GlossaryEntryIn(BaseModel):
    term: str = Field(min_length=1, max_length=255)
    definition: str = Field(min_length=1)
    category: str = "Общее"


class KnowledgeBaseIn(BaseModel):
    case_id: str
    task_type: str = "tabular"
    problem_type: Optional[str] = "binary_classification"
    features_json: dict[str, Any] = Field(default_factory=dict)
    embedding_json: list[float] = Field(default_factory=list)
    best_model: str
    hyperparams_json: dict[str, Any] = Field(default_factory=dict)
    metrics_json: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    target_column: Optional[str] = None


TokenResponse.model_rebuild()
