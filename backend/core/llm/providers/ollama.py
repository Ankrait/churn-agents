"""Провайдер Ollama (локальный HTTP API)."""
from __future__ import annotations

from typing import Any, Optional

import httpx

from backend.core.config import get_settings
from backend.core.llm.providers.base import BaseLLMProvider, LLMProviderError, ProviderResponse
from backend.core.llm.providers.utils import extract_json, normalize_tool_payload
from backend.core.models import ToolCall


class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def _chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
        if response.status_code >= 400:
            raise LLMProviderError(f"Ollama HTTP {response.status_code}: {response.text[:300]}")
        return response.json()

    async def tool_call(
        self,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "tools": tools,
            "stream": False,
            "options": {"temperature": 0.0, "seed": get_settings().llm_seed},
        }
        data = await self._chat(payload)
        message = data.get("message", {})
        content = message.get("content", "") or ""
        tool_call = None
        raw_calls = message.get("tool_calls") or []
        if raw_calls:
            function = raw_calls[0].get("function", {})
            call = normalize_tool_payload(
                {"name": function.get("name"), "arguments": function.get("arguments")}
            )
            if call:
                tool_call = ToolCall(name=call["name"], arguments=call["arguments"], reasoning=content)
        if tool_call is None:
            parsed = extract_json(content)
            call = normalize_tool_payload(parsed)
            if call:
                tool_call = ToolCall(
                    name=call["name"],
                    arguments=call["arguments"],
                    reasoning=parsed.get("reasoning", "") if parsed else "",
                )
        if tool_call is None:
            raise LLMProviderError("Ollama не вернула корректный tool call")
        return ProviderResponse(
            text=content,
            tool_call=tool_call,
            model=self.model,
            provider=self.name,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            raw=data,
        )

    async def complete(
        self,
        system: str,
        prompt: str,
        metadata: Optional[dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> ProviderResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": get_settings().llm_seed,
            },
        }
        if (metadata or {}).get("json", False):
            payload["format"] = "json"
        data = await self._chat(payload)
        content = data.get("message", {}).get("content", "") or ""
        return ProviderResponse(
            text=content,
            model=self.model,
            provider=self.name,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            raw=data,
        )

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
            if response.status_code != 200:
                return False
            models = response.json().get("models") or []
            names = {str(item.get("name") or item.get("model")) for item in models}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:  # noqa: BLE001
            return False
