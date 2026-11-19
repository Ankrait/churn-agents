"""Тесты провайдера Ollama: health учитывает наличие конкретной модели."""
from __future__ import annotations

import httpx
import respx

from backend.core.llm.providers.ollama import OllamaProvider

BASE_URL = "http://ollama.test:11434"
MODEL = "qwen2.5-coder:7b"


def _provider(model: str = MODEL) -> OllamaProvider:
    return OllamaProvider(BASE_URL, model)


async def test_health_true_when_model_is_pulled() -> None:
    with respx.mock:
        respx.get(f"{BASE_URL}/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": MODEL}]})
        )
        assert await _provider().health() is True


async def test_health_true_for_latest_suffix() -> None:
    with respx.mock:
        respx.get(f"{BASE_URL}/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:latest"}]})
        )
        assert await _provider("qwen2.5-coder").health() is True


async def test_health_false_when_model_is_missing() -> None:
    with respx.mock:
        respx.get(f"{BASE_URL}/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "llama3.1:8b"}]})
        )
        assert await _provider().health() is False


async def test_health_false_on_server_error() -> None:
    with respx.mock:
        respx.get(f"{BASE_URL}/api/tags").mock(return_value=httpx.Response(500))
        assert await _provider().health() is False


async def test_health_false_when_ollama_is_unreachable() -> None:
    with respx.mock:
        respx.get(f"{BASE_URL}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
        assert await _provider().health() is False
