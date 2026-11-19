"""Настройки приложения: пути, валидаторы, производные свойства."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.core.config import DEFAULT_JWT_SECRET, Settings, _resolve


def test_settings_defaults_and_properties() -> None:
    settings = Settings(_env_file=None, JWT_SECRET_KEY="x" * 40)
    assert settings.async_database_url.startswith("sqlite+aiosqlite:///")
    assert settings.ollama_url.endswith("/api/generate")
    assert settings.qdrant_enabled is False
    assert settings.samples_dir.name == "samples"
    assert settings.models_dir.name == "models"
    assert settings.eval_dir.name == "eval"
    assert settings.report_dir.name == "report"
    assert settings.import_dir == settings.data_path / "import"


def test_async_database_url_conversion() -> None:
    postgres = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@db:5432/mfl",
        JWT_SECRET_KEY="x" * 40,
    )
    assert postgres.async_database_url == "postgresql+asyncpg://user:pass@db:5432/mfl"
    sqlite = Settings(
        _env_file=None,
        database_url="sqlite:///data/local.db",
        JWT_SECRET_KEY="x" * 40,
    )
    assert sqlite.async_database_url == "sqlite+aiosqlite:///data/local.db"
    custom = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///tmp/x.db",
        JWT_SECRET_KEY="x" * 40,
    )
    assert custom.async_database_url == "sqlite+aiosqlite:///tmp/x.db"


def test_cors_parsing() -> None:
    json_style = Settings(
        _env_file=None,
        cors_origins='["http://a.test","http://b.test"]',
        JWT_SECRET_KEY="x" * 40,
    )
    assert json_style.cors_origins_list == ["http://a.test", "http://b.test"]
    csv_style = Settings(
        _env_file=None,
        cors_origins="http://a.test, http://b.test",
        JWT_SECRET_KEY="x" * 40,
    )
    assert csv_style.cors_origins_list == ["http://a.test", "http://b.test"]
    broken = Settings(
        _env_file=None,
        cors_origins='["http://a.test"',
        JWT_SECRET_KEY="x" * 40,
    )
    assert broken.cors_origins_list == ['["http://a.test"']


def test_agent_engine_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, agent_engine="unknown")
    valid = Settings(_env_file=None, agent_engine=" MOCK ")
    assert valid.agent_engine == "mock"


def test_production_secret_guard() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, debug=False, JWT_SECRET_KEY=DEFAULT_JWT_SECRET)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, debug=False, JWT_SECRET_KEY="short")
    production = Settings(_env_file=None, debug=False, JWT_SECRET_KEY="y" * 48)
    assert production.debug is False


def test_resolve_relative_and_absolute(tmp_path) -> None:
    absolute = tmp_path / "x.csv"
    assert _resolve(absolute) == absolute.resolve()
    relative = _resolve("data/samples/churn.csv")
    assert relative.is_absolute()
    assert relative.name == "churn.csv"
