"""Единый клиент для прямых обращений к LLM вне агентов.

Используется служебными сценариями (описания, сводки, проверка здоровья),
когда не требуется Tool Calling. Все вызовы проходят через `LLMManager`
с retry/fallback и записью в `llm_calls`.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from backend.core.llm.manager import LLMError, LLMManager
from backend.core.llm.providers.utils import extract_json
from backend.utils.llm_processing import clean_llm_text
from backend.utils.logging import get_logger

logger = get_logger(__name__)


def build_manager(provider: Optional[str] = None) -> LLMManager:
    """Создаёт менеджер с провайдером по умолчанию из конфигурации."""
    return LLMManager(provider_name=provider)


async def complete(
    prompt: str,
    *,
    system: str = "",
    temperature: float = 0.2,
    max_tokens: int = 800,
    request_id: str = "",
    agent_name: str = "llm_client",
    provider: Optional[str] = None,
) -> str:
    """Возвращает очищенный текстовый ответ модели."""
    manager = build_manager(provider)
    text = await manager.complete(
        system=system,
        prompt=prompt,
        request_id=request_id,
        agent_name=agent_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return clean_llm_text(text)


async def complete_json(
    prompt: str,
    *,
    system: str = "Отвечай строго валидным JSON без пояснений.",
    temperature: float = 0.0,
    max_tokens: int = 800,
    request_id: str = "",
    agent_name: str = "llm_client",
    provider: Optional[str] = None,
) -> dict[str, Any]:
    """Запрашивает JSON и извлекает первый корректный объект."""
    manager = build_manager(provider)
    text = await manager.complete(
        system=system,
        prompt=prompt,
        metadata={"json": True},
        request_id=request_id,
        agent_name=agent_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    parsed = extract_json(text)
    if parsed is None:
        raise LLMError("Модель не вернула корректный JSON")
    return parsed


async def health(provider: Optional[str] = None) -> dict[str, Any]:
    """Проверка доступности основного и резервного провайдеров."""
    try:
        return await build_manager(provider).health()
    except Exception as exc:  # noqa: BLE001
        logger.warning("llm_health_failed: %s", exc)
        return {"healthy": False, "error": str(exc)}


def dumps(value: Any) -> str:
    """Компактная сериализация для включения в prompt."""
    return json.dumps(value, ensure_ascii=False, default=str)
