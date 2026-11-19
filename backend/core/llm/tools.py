"""Реестр инструментов (Tool Calling).

LLM не генерирует Python-код: она возвращает имя инструмента и JSON-аргументы,
которые валидируются Pydantic-моделью и исполняются в изолированном реестре.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from backend.core.models import ToolResult
from backend.data.datasets import DatasetStore
from backend.tabular.training import ToolExecutionError, fit_and_evaluate, tools_for_problem
from backend.timeseries.classical import fit_series
from backend.utils.logging import get_logger

logger = get_logger(__name__)


# ── Аргументы инструментов ────────────────────────────────────────────────────
class _BaseArgs(BaseModel):
    model_config = {"extra": "forbid"}


class LogisticRegressionArgs(_BaseArgs):
    C: float = Field(1.0, gt=0, le=100, description="Обратная сила регуляризации (меньше — сильнее)")
    max_iter: int = Field(1000, ge=100, le=5000, description="Максимум итераций оптимизатора")
    class_weight: Optional[Literal["balanced"]] = Field(
        "balanced", description="'balanced' компенсирует дисбаланс классов"
    )
    threshold: float = Field(0.5, gt=0, lt=1, description="Порог вероятности для класса 1")


class RandomForestArgs(_BaseArgs):
    n_estimators: int = Field(250, ge=20, le=1000, description="Число деревьев")
    max_depth: Optional[int] = Field(10, ge=2, le=60, description="Максимальная глубина дерева")
    min_samples_leaf: int = Field(8, ge=1, le=100, description="Минимум объектов в листе")
    max_features: Optional[Literal["sqrt", "log2"]] = Field("sqrt", description="Признаков на сплит")
    class_weight: Optional[Literal["balanced"]] = Field("balanced", description="Балансировка классов")
    threshold: float = Field(0.5, gt=0, lt=1)


class XGBoostArgs(_BaseArgs):
    n_estimators: int = Field(180, ge=20, le=2000, description="Число деревьев")
    max_depth: int = Field(3, ge=2, le=16, description="Глубина деревьев")
    learning_rate: float = Field(0.06, gt=0, le=1, description="Темп обучения")
    subsample: float = Field(0.9, gt=0, le=1)
    colsample_bytree: float = Field(0.9, gt=0, le=1)
    reg_lambda: float = Field(2.0, ge=0, le=100)
    scale_pos_weight: Optional[float] = Field(None, gt=0, description="Вес положительного класса")
    threshold: float = Field(0.5, gt=0, lt=1)


class GradientBoostingArgs(_BaseArgs):
    n_estimators: int = Field(200, ge=20, le=1500)
    max_depth: int = Field(3, ge=2, le=12)
    learning_rate: float = Field(0.08, gt=0, le=1)
    min_samples_leaf: int = Field(2, ge=1, le=100)
    subsample: float = Field(1.0, gt=0, le=1)
    threshold: float = Field(0.5, gt=0, lt=1)


class SarimaArgs(_BaseArgs):
    order: list[int] = Field(default_factory=lambda: [1, 1, 1], min_length=3, max_length=3)
    seasonal_order: list[int] = Field(
        default_factory=lambda: [0, 0, 0, 0], min_length=4, max_length=4
    )


class ETSArgs(_BaseArgs):
    trend: Optional[Literal["add", "mul"]] = Field("add", description="Компонента тренда")
    seasonal: Optional[Literal["add", "mul"]] = Field("add", description="Компонента сезонности")
    seasonal_periods: Optional[int] = Field(None, ge=2, le=365)
    damped_trend: bool = False


class TSXGBoostArgs(_BaseArgs):
    lags: int = Field(24, ge=2, le=336, description="Количество лагов")
    n_estimators: int = Field(300, ge=20, le=2000)
    max_depth: int = Field(4, ge=2, le=16)
    learning_rate: float = Field(0.05, gt=0, le=1)
    subsample: float = Field(0.9, gt=0, le=1)
    colsample_bytree: float = Field(0.9, gt=0, le=1)


# ── Контекст исполнения ───────────────────────────────────────────────────────
@dataclass
class ToolContext:
    dataset_id: str
    task_type: str = "tabular"
    problem_type: Optional[str] = None
    horizon: int = 1
    save_artifacts: bool = True
    artifact_tag: str = ""


Handler = Callable[[ToolContext, BaseModel], ToolResult | Awaitable[ToolResult]]


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler
    task_type: str
    problem_types: tuple[str, ...]

    def openai_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def prompt_line(self) -> str:
        schema = self.args_model.model_json_schema()
        props = ", ".join(
            f"{name}: {info.get('type', info.get('anyOf', 'any'))}"
            for name, info in schema.get("properties", {}).items()
        )
        return f"- {self.name}: {self.description} Аргументы: {props}."


# ── Обработчики ───────────────────────────────────────────────────────────────
def _tabular_handler(tool_name: str):
    def handler(context: ToolContext, args: BaseModel) -> ToolResult:
        if context.task_type != "tabular":
            raise ToolExecutionError("Табличный инструмент вызван для временного ряда")
        dataset = DatasetStore.get(context.dataset_id)
        return fit_and_evaluate(
            dataset,
            tool_name,
            args.model_dump(exclude_none=False),
            save_artifacts=context.save_artifacts,
            artifact_tag=context.artifact_tag,
        )

    return handler


def _timeseries_handler(tool_name: str):
    def handler(context: ToolContext, args: BaseModel) -> ToolResult:
        if context.task_type != "timeseries":
            raise ToolExecutionError("Инструмент временного ряда вызван для таблицы")
        series = DatasetStore.get(context.dataset_id)
        return fit_series(
            series,
            tool_name,
            args.model_dump(exclude_none=False, exclude={"horizon"} if False else None),
            save_artifacts=context.save_artifacts,
            artifact_tag=context.artifact_tag,
        )

    return handler


TABULAR_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="fit_logistic_regression",
        description=(
            "Логистическая регрессия — быстрая и интерпретируемая линейная модель. "
            "Подходит для небольших выборок, линейных зависимостей и случаев, когда важна "
            "объяснимость (например, факторы оттока). Может недооценить нелинейные эффекты."
        ),
        args_model=LogisticRegressionArgs,
        handler=_tabular_handler("fit_logistic_regression"),
        task_type="tabular",
        problem_types=("binary_classification", "multiclass_classification"),
    ),
    ToolSpec(
        name="fit_random_forest",
        description=(
            "Случайный лес — ансамбль деревьев, устойчивый к нелинейностям, выбросам и "
            "смешанным типам признаков. Хороший выбор при среднем объёме данных и "
            "дисбалансе классов; менее интерпретируем, чем регрессия."
        ),
        args_model=RandomForestArgs,
        handler=_tabular_handler("fit_random_forest"),
        task_type="tabular",
        problem_types=("binary_classification", "multiclass_classification", "regression"),
    ),
    ToolSpec(
        name="fit_tabular_xgboost",
        description=(
            "XGBoost — градиентный бустинг, обычно даёт лучшее качество на табличных "
            "данных при достаточном объёме (сотни+ строк). Учитывает нелинейности и "
            "взаимодействия; требует контроля переобучения."
        ),
        args_model=XGBoostArgs,
        handler=_tabular_handler("fit_tabular_xgboost"),
        task_type="tabular",
        problem_types=("binary_classification", "multiclass_classification", "regression"),
    ),
    ToolSpec(
        name="fit_gradient_boosting",
        description=(
            "Gradient Boosting (sklearn) — классический бустинг, компромисс между "
            "качеством и простотой. Полезен как альтернатива XGBoost на малых данных."
        ),
        args_model=GradientBoostingArgs,
        handler=_tabular_handler("fit_gradient_boosting"),
        task_type="tabular",
        problem_types=("binary_classification", "multiclass_classification", "regression"),
    ),
]

TIMESERIES_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="fit_sarima",
        description=(
            "SARIMA/SARIMAX — классическая статистическая модель для временных рядов. "
            "Хороша при выраженном тренде и сезонности, даёт доверительные интервалы."
        ),
        args_model=SarimaArgs,
        handler=_timeseries_handler("fit_sarima"),
        task_type="timeseries",
        problem_types=("forecasting",),
    ),
    ToolSpec(
        name="fit_ets",
        description=(
            "ETS (экспоненциальное сглаживание) — устойчивая модель для рядов с трендом "
            "и сезонностью, особенно при короткой истории."
        ),
        args_model=ETSArgs,
        handler=_timeseries_handler("fit_ets"),
        task_type="timeseries",
        problem_types=("forecasting",),
    ),
    ToolSpec(
        name="fit_ts_xgboost",
        description=(
            "XGBoost на лагах — ML-подход к прогнозированию ряда, учитывает нелинейные "
            "зависимости; хорош при большом объёме данных и экзогенных признаках."
        ),
        args_model=TSXGBoostArgs,
        handler=_timeseries_handler("fit_ts_xgboost"),
        task_type="timeseries",
        problem_types=("forecasting",),
    ),
]


class ToolRegistry:
    def __init__(self, tools: Optional[list[ToolSpec]] = None):
        self._tools: dict[str, ToolSpec] = {}
        for tool in tools or (TABULAR_TOOLS + TIMESERIES_TOOLS):
            self.register(tool)

    def register(self, tool: ToolSpec) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Инструмент {tool.name} уже зарегистрирован")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def available(self, task_type: str, problem_type: Optional[str] = None) -> list[ToolSpec]:
        if task_type == "timeseries":
            return [tool for tool in self._tools.values() if tool.task_type == "timeseries"]
        allowed = set(tools_for_problem(problem_type))
        return [
            tool
            for tool in self._tools.values()
            if tool.task_type == "tabular" and tool.name in allowed
        ]

    def schemas(self, task_type: str, problem_type: Optional[str] = None) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self.available(task_type, problem_type)]

    def prompt_catalog(self, task_type: str, problem_type: Optional[str] = None) -> str:
        return "\n".join(tool.prompt_line() for tool in self.available(task_type, problem_type))

    async def execute(self, name: str, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            raise ToolExecutionError(f"Инструмент '{name}' не найден в реестре")
        if tool.task_type != context.task_type:
            raise ToolExecutionError(
                f"Инструмент '{name}' предназначен для task_type={tool.task_type}"
            )
        try:
            args = tool.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            raise ToolExecutionError(f"Некорректные аргументы инструмента {name}: {exc.errors()}") from exc
        logger.info(
            "tool_execute",
            extra={"extra_fields": {"tool": name, "dataset_id": context.dataset_id}},
        )
        result = await asyncio.to_thread(tool.handler, context, args)
        return result


tool_registry = ToolRegistry()
