"""Базовый интерфейс LLM-провайдера."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.core.models import ToolCall


class LLMProviderError(RuntimeError):
    pass


@dataclass
class ProviderResponse:
    text: str = ""
    tool_call: Optional[ToolCall] = None
    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider(ABC):
    name = "base"
    model = ""

    @abstractmethod
    async def tool_call(
        self,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        raise NotImplementedError

    @abstractmethod
    async def complete(
        self,
        system: str,
        prompt: str,
        metadata: Optional[dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> ProviderResponse:
        raise NotImplementedError

    async def health(self) -> bool:
        return True
