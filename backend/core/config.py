"""Конфигурация приложения (pydantic-settings).

Все пути по умолчанию разрешаются относительно корня проекта, поэтому
приложение одинаково работает из любого каталога и в Docker.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_JWT_SECRET = "change-me-in-production-please"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p.resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        protected_namespaces=(),
    )

    # ── Приложение ────────────────────────────────────────────────────────────
    project_name: str = "MLF Churn Agents"
    version: str = "1.0.0"
    env: str = "local"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = '["http://localhost:8000","http://127.0.0.1:8000","http://localhost:8501"]'

    # ── Хранилище ─────────────────────────────────────────────────────────────
    database_url: str = f"sqlite+aiosqlite:///{(BASE_DIR / 'data' / 'mfl.db').as_posix()}"
    data_dir: str = "data"
    artifacts_dir: str = "data/artifacts"
    upload_dir: str = "data/uploads"

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm_provider: str = "mock"
    llm_fallback: str = "mock"
    agent_engine: str = "auto"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_api_model: str = "gpt-4o-mini"
    hf_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    hf_token: str = ""
    llm_timeout: float = 120.0
    llm_max_retries: int = 3
    llm_seed: int = 42

    # ── RAG ───────────────────────────────────────────────────────────────────
    vector_backend: str = "faiss"  # faiss | qdrant | numpy
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "mfl_cases"
    embedding_backend: str = "auto"  # auto | sentence-transformers | hashing
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384
    fingerprint_dim: int = 128
    rag_top_k: int = 5
    rag_rrf_k: int = 60

    # ── Кэш / воркер ──────────────────────────────────────────────────────────
    cache_backend: str = "db"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    worker_mode: str = "inline"  # inline | celery
    max_iterations: int = 3
    active_learning_enabled: bool = True
    eval_mode: str = "full"

    # ── Безопасность ──────────────────────────────────────────────────────────
    jwt_secret_key: str = Field(
        default=DEFAULT_JWT_SECRET,
        validation_alias=AliasChoices("JWT_SECRET_KEY", "AUTH_SECRET"),
    )
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 720
    auth_required: bool = False

    # ── Прочее ────────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: str = "logs/app.log"
    log_json: bool = False
    auto_bootstrap: bool = True
    kaggle_dataset: str = ""
    ollama_num_parallel: int = 2
    hf_fallback_enabled: bool = True

    @field_validator("llm_provider", "llm_fallback", "vector_backend", "cache_backend", "worker_mode", "embedding_backend")
    @classmethod
    def _normalize_choice(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("agent_engine")
    @classmethod
    def _validate_agent_engine(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"auto", "ollama", "huggingface", "mock", "api"}:
            raise ValueError("AGENT_ENGINE должен быть auto|ollama|huggingface|mock|api")
        return value

    @model_validator(mode="after")
    def _validate_production(self) -> "Settings":
        if not self.debug:
            if self.jwt_secret_key == DEFAULT_JWT_SECRET:
                raise ValueError("JWT_SECRET_KEY не должен совпадать со значением по умолчанию при DEBUG=false")
            if len(self.jwt_secret_key) < 32:
                raise ValueError("JWT_SECRET_KEY должен содержать минимум 32 символа при DEBUG=false")
        return self

    # ── Совместимые свойства ──────────────────────────────────────────────────
    @property
    def app_name(self) -> str:
        return self.project_name

    @property
    def auth_secret(self) -> str:
        return self.jwt_secret_key

    @property
    def access_token_ttl_minutes(self) -> int:
        return self.jwt_expiration_minutes

    @property
    def cors_origins_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw.startswith("["):
            import json

            try:
                return [str(item) for item in json.loads(raw)]
            except json.JSONDecodeError:
                pass
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def async_database_url(self) -> str:
        url = self.database_url
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+asyncpg://", 1)
        if url.startswith("sqlite:///"):
            return url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
        return url

    @property
    def ollama_url(self) -> str:
        return self.ollama_base_url.rstrip("/") + "/api/generate"

    @property
    def qdrant_enabled(self) -> bool:
        return self.vector_backend == "qdrant"

    # ── Пути ──────────────────────────────────────────────────────────────────
    @property
    def base_dir(self) -> Path:
        return BASE_DIR

    @property
    def data_path(self) -> Path:
        return _resolve(self.data_dir)

    @property
    def artifacts_path(self) -> Path:
        return _resolve(self.artifacts_dir)

    @property
    def upload_path(self) -> Path:
        return _resolve(self.upload_dir)

    @property
    def log_path(self) -> Path:
        return _resolve(self.log_file)

    @property
    def import_dir(self) -> Path:
        return self.data_path / "import"

    @property
    def samples_dir(self) -> Path:
        return self.data_path / "samples"

    @property
    def sample_dataset(self) -> Path:
        return self.samples_dir / "churn.csv"

    @property
    def prepared_dir(self) -> Path:
        return self.artifacts_path / "prepared"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_path / "models"

    @property
    def predictions_dir(self) -> Path:
        return self.artifacts_path / "predictions"

    @property
    def eval_dir(self) -> Path:
        return self.artifacts_path / "eval"

    @property
    def report_dir(self) -> Path:
        return self.artifacts_path / "report"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_path,
            self.import_dir,
            self.samples_dir,
            self.upload_path,
            self.artifacts_path,
            self.prepared_dir,
            self.models_dir,
            self.predictions_dir,
            self.eval_dir,
            self.report_dir,
            self.log_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def reload_settings() -> Settings:
    """Сброс кэша настроек — используется в тестах."""
    get_settings.cache_clear()
    return get_settings()
