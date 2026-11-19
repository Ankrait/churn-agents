"""Менеджер LLM: роутинг провайдеров, retry/fallback, логирование вызовов."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from backend.core.config import get_settings
from backend.core.llm.providers.api import APIProvider
from backend.core.llm.providers.base import BaseLLMProvider, ProviderResponse
from backend.core.llm.providers.hf_local import HFProvider
from backend.core.llm.providers.mock import MockProvider
from backend.core.llm.providers.ollama import OllamaProvider
from backend.core.llm.providers.utils import extract_json
from backend.core.models import LLMUsage, ToolCall
from backend.utils.llm_logger import count_tokens, log_llm_call
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class LLMError(RuntimeError):
    pass


def _optional_score(value: Any) -> Optional[float]:
    try:
        return None if value is None else max(0.0, min(10.0, float(value)))
    except (TypeError, ValueError):
        return None


def build_provider(name: str) -> BaseLLMProvider:
    settings = get_settings()
    name = (name or "mock").lower()
    if name == "ollama":
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model, settings.llm_timeout)
    if name == "hf":
        return HFProvider(settings.hf_model)
    if name == "api":
        return APIProvider(
            settings.llm_api_base, settings.llm_api_key, settings.llm_api_model, settings.llm_timeout
        )
    return MockProvider()


class LLMManager:
    def __init__(
        self,
        provider_name: Optional[str] = None,
        fallback_name: Optional[str] = None,
        max_retries: Optional[int] = None,
    ):
        settings = get_settings()
        self.provider_name = (provider_name or settings.llm_provider).lower()
        self.fallback_name = (fallback_name or settings.llm_fallback).lower()
        self.max_retries = max(1, max_retries or settings.llm_max_retries)
        self.primary = build_provider(self.provider_name)
        self.fallback: Optional[BaseLLMProvider] = (
            build_provider(self.fallback_name) if self.fallback_name != self.provider_name else None
        )
        self.last_usage: Optional[LLMUsage] = None
        self.total_tokens = 0

    @property
    def model_name(self) -> str:
        return self.primary.model

    async def health(self) -> dict[str, Any]:
        primary_ok = await self.primary.health()
        fallback_ok = await self.fallback.health() if self.fallback else False
        return {
            "provider": self.provider_name,
            "model": self.primary.model,
            "healthy": primary_ok,
            "fallback": self.fallback_name,
            "fallback_healthy": fallback_ok,
            "active": self.provider_name if primary_ok else self.fallback_name,
        }

    async def tool_call(
        self,
        *,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
        request_id: str = "",
        agent_name: str = "model_selector",
    ) -> ToolCall:
        allowed_names = {tool["function"]["name"] for tool in tools}
        errors: list[str] = []
        for attempt in range(1, self.max_retries + 1):
            response = await self._try_provider(
                self.primary, system, prompt, tools, metadata, request_id, agent_name, attempt
            )
            if response is not None:
                call = self._validate_call(response, allowed_names)
                if call is not None:
                    call.fallback_used = False
                    return call
                errors.append("LLM вернула инструмент вне реестра")
            await asyncio.sleep(min(0.2 * attempt, 1.0))

        if self.fallback is not None:
            logger.warning("llm_fallback_used", extra={"extra_fields": {"provider": self.fallback_name}})
            response = await self._try_provider(
                self.fallback,
                system,
                prompt,
                tools,
                metadata,
                request_id,
                agent_name,
                attempt=1,
                fallback=True,
            )
            if response is not None:
                call = self._validate_call(response, allowed_names)
                if call is not None:
                    call.fallback_used = True
                    return call
        raise LLMError("Не удалось получить корректный Tool Call: " + "; ".join(errors[-3:]))

    async def _try_provider(
        self,
        provider: BaseLLMProvider,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]],
        request_id: str,
        agent_name: str,
        attempt: int,
        fallback: bool = False,
    ) -> Optional[ProviderResponse]:
        started = time.perf_counter()
        try:
            response = await provider.tool_call(system, prompt, tools, metadata)
        except Exception as exc:  # noqa: BLE001
            latency = (time.perf_counter() - started) * 1000
            logger.warning(
                "llm_tool_call_failed",
                extra={
                    "extra_fields": {
                        "provider": provider.name,
                        "attempt": attempt,
                        "error": str(exc)[:500],
                    }
                },
            )
            await log_llm_call(
                request_id=request_id,
                agent_name=agent_name,
                model_name=provider.model,
                provider=provider.name,
                prompt=prompt,
                response_text="",
                latency_ms=latency,
                status="error",
                error=f"{type(exc).__name__}: {str(exc)[:500]}",
            )
            return None
        latency = (time.perf_counter() - started) * 1000
        prompt_tokens = response.prompt_tokens or count_tokens(system + prompt)
        completion_tokens = response.completion_tokens or count_tokens(response.text)
        self.last_usage = LLMUsage(
            provider=provider.name,
            model=response.model or provider.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency, 2),
            success=True,
        )
        self.total_tokens += prompt_tokens + completion_tokens
        await log_llm_call(
            request_id=request_id,
            agent_name=agent_name,
            model_name=response.model or provider.model,
            provider=provider.name,
            prompt=prompt,
            response_text=response.text,
            latency_ms=latency,
            status="ok",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return response

    def _validate_call(self, response: ProviderResponse, allowed_names: set[str]) -> Optional[ToolCall]:
        call = response.tool_call
        if call is None:
            parsed = extract_json(response.text)
            if parsed:
                name = parsed.get("tool") or parsed.get("name")
                arguments = parsed.get("arguments") or {}
                if name:
                    call = ToolCall(name=str(name), arguments=arguments if isinstance(arguments, dict) else {})
        if call is None or call.name not in allowed_names:
            return None
        return call

    async def complete(
        self,
        *,
        system: str,
        prompt: str,
        metadata: Optional[dict[str, Any]] = None,
        request_id: str = "",
        agent_name: str = "agent",
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> str:
        for provider in [self.primary] + ([self.fallback] if self.fallback else []):
            started = time.perf_counter()
            try:
                response = await provider.complete(
                    system, prompt, metadata, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001
                latency = (time.perf_counter() - started) * 1000
                logger.warning("llm_complete_failed: %s", exc)
                await log_llm_call(
                    request_id=request_id,
                    agent_name=agent_name,
                    model_name=provider.model,
                    provider=provider.name,
                    prompt=prompt,
                    response_text="",
                    latency_ms=latency,
                    status="error",
                    error=f"{type(exc).__name__}: {str(exc)[:500]}",
                )
                continue
            latency = (time.perf_counter() - started) * 1000
            prompt_tokens = response.prompt_tokens or count_tokens(system + prompt)
            completion_tokens = response.completion_tokens or count_tokens(response.text)
            self.last_usage = LLMUsage(
                provider=provider.name,
                model=response.model or provider.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round(latency, 2),
                success=True,
            )
            self.total_tokens += prompt_tokens + completion_tokens
            await log_llm_call(
                request_id=request_id,
                agent_name=agent_name,
                model_name=response.model or provider.model,
                provider=provider.name,
                prompt=prompt,
                response_text=response.text,
                latency_ms=latency,
                status="ok",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            return response.text
        raise LLMError("Все LLM-провайдеры недоступны")

    async def judge(
        self,
        *,
        system: str,
        prompt: str,
        metadata: Optional[dict[str, Any]],
        request_id: str = "",
        agent_name: str = "critic",
    ) -> dict[str, Any]:
        text = await self.complete(
            system=system,
            prompt=prompt,
            metadata={**(metadata or {}), "task": "critic", "json": True},
            request_id=request_id,
            agent_name=agent_name,
            temperature=0.0,
            max_tokens=500,
        )
        parsed = extract_json(text)
        if not parsed or "score" not in parsed:
            raise LLMError("Critic вернул ответ без корректного JSON")
        try:
            score = float(parsed["score"])
        except (TypeError, ValueError) as exc:
            raise LLMError("Critic вернул нечисловой score") from exc
        return {
            "score": max(0.0, min(10.0, score)),
            "quality": _optional_score(parsed.get("quality")),
            "robustness": _optional_score(parsed.get("robustness")),
            "interpretability": _optional_score(parsed.get("interpretability")),
            "reasoning": str(parsed.get("reasoning", "")),
            "suggestions": [str(item) for item in parsed.get("suggestions", []) if str(item).strip()],
            "action": str(parsed.get("action", "revise")),
        }


_manager: Optional[LLMManager] = None


def get_llm_manager() -> LLMManager:
    global _manager
    if _manager is None:
        _manager = LLMManager()
    return _manager


def reset_llm_manager() -> None:
    global _manager
    _manager = None
