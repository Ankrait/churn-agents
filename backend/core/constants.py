"""Константы домена: модели, режимы оценки, пороги, роли."""
from __future__ import annotations

from typing import Any

TASK_TYPES = ("tabular", "timeseries")
PROBLEM_TYPES = ("binary_classification", "multiclass_classification", "regression", "forecasting")

TABULAR_TOOL_NAMES = (
    "fit_logistic_regression",
    "fit_random_forest",
    "fit_tabular_xgboost",
    "fit_gradient_boosting",
)
TIMESERIES_TOOL_NAMES = ("fit_sarima", "fit_ets", "fit_ts_xgboost")

CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss")
REGRESSION_METRICS = ("mae", "rmse", "r2", "mape", "smape", "wape", "mase")

# ── Агентный цикл ─────────────────────────────────────────────────────────────
CRITIC_PASS_THRESHOLD = 7.0
ADAPTIVE_BUDGET_LOW = 4.0
ADAPTIVE_BUDGET_MID = 7.0
MAX_PIPELINE_ITERATIONS = 3
DEFAULT_LLM_SEED = 42

# ── Роли и безопасность ───────────────────────────────────────────────────────
ROLES = ("user", "editor", "admin")
DEFAULT_ADMIN_EMAIL = "admin@example.com"
DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "Admin12345"

# ── HITL ──────────────────────────────────────────────────────────────────────
HITL_STATUSES = ("pending", "confirmed", "rejected")
HITL_ACTIONS = ("accept", "change_model", "change_threshold", "retry")

# ── Кэш ───────────────────────────────────────────────────────────────────────
CACHEABLE_DOMAIN = "general"

# ── Оценка (ablation grid) ────────────────────────────────────────────────────
# Восемь режимов: базовый, два варианта RAG, только агенты и их комбинации.
EVAL_MODES: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "LLM only",
        "use_kb": False,
        "retrieval": "none",
        "use_critic": False,
        "use_editor": False,
        "description": "LLM выбирает модель без базы знаний и агентной проверки.",
    },
    "kb_glossary": {
        "label": "LLM + глоссарий",
        "use_kb": False,
        "retrieval": "none",
        "use_glossary": True,
        "use_critic": False,
        "use_editor": False,
        "description": "В промпт добавляются определения метрик и бизнес-терминов.",
    },
    "rag_bm25": {
        "label": "LLM + KB (BM25)",
        "use_kb": True,
        "retrieval": "bm25",
        "use_glossary": True,
        "use_critic": False,
        "use_editor": False,
        "description": "Лексический поиск похожих кейсов в базе знаний.",
    },
    "rag_hybrid": {
        "label": "LLM + KB (BM25 + vector)",
        "use_kb": True,
        "retrieval": "hybrid",
        "use_glossary": True,
        "use_critic": False,
        "use_editor": False,
        "description": "Гибридный RAG с Reciprocal Rank Fusion.",
    },
    "agents_only": {
        "label": "Critic + Editor без KB",
        "use_kb": False,
        "retrieval": "none",
        "use_critic": True,
        "use_editor": True,
        "description": "Агентная проверка и коррекция без базы знаний.",
    },
    "rag_hybrid_critic": {
        "label": "RAG + Critic",
        "use_kb": True,
        "retrieval": "hybrid",
        "use_glossary": True,
        "use_critic": True,
        "use_editor": False,
        "description": "Гибридный RAG и LLM-судья.",
    },
    "rag_hybrid_editor": {
        "label": "RAG + Editor",
        "use_kb": True,
        "retrieval": "hybrid",
        "use_glossary": True,
        "use_critic": False,
        "use_editor": True,
        "description": "Гибридный RAG и коррекция гиперпараметров.",
    },
    "full": {
        "label": "RAG + Critic + Editor",
        "use_kb": True,
        "retrieval": "hybrid",
        "use_glossary": True,
        "use_critic": True,
        "use_editor": True,
        "description": "Полный пайплайн: RAG, валидатор, критик, редактор.",
    },
}

DEFAULT_EVAL_MODES = ("baseline", "rag_hybrid", "agents_only", "full")
ALL_EVAL_MODES = tuple(EVAL_MODES)

# ── Данные ────────────────────────────────────────────────────────────────────
TARGET_CANDIDATES = (
    "churn",
    "target",
    "label",
    "exited",
    "attrition",
    "is_churn",
    "отток",
    "y",
)
ID_LIKE = ("id", "uuid", "guid", "index", "row_id", "customer_id")

DATA_FRACTIONS = (0.1, 0.2, 0.5, 1.0)
EVAL_REPEATS = 3

# ── Глоссарий ─────────────────────────────────────────────────────────────────
GLOSSARY_DOMAINS = ("ml", "business", "statistics", "retention", "data_quality")

# ── Прочее ────────────────────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls", ".parquet", ".json")
