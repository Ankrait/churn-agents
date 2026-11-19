"""Внешние API: OpenAI-совместимые (OpenAI, Groq, OpenRouter) и Anthropic."""
from __future__ import annotations

from typing import Any, Optional

import httpx

from backend.core.config import get_settings
from backend.core.llm.providers.base import BaseLLMProvider, LLMProviderError, ProviderResponse
from backend.core.llm.providers.utils import extract_json, normalize_tool_payload
from backend.core.models import ToolCall


class APIProvider(BaseLLMProvider):
    name = "api"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.is_anthropic = "anthropic" in self.base_url

    def _headers(self) -> dict[str, str]:
        if self.is_anthropic:
            return {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def tool_call(
        self,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if self.is_anthropic:
                anthropic_tools = [
                    {
                        "name": tool["function"]["name"],
                        "description": tool["function"].get("description", ""),
                        "input_schema": tool["function"].get("parameters", {}),
                    }
                    for tool in tools
                ]
                payload = {
                    "model": self.model,
                    "max_tokens": 700,
                    "system": system,
                    "messages": [{"role": "user", "content": prompt}],
                    "tools": anthropic_tools,
                }
                response = await client.post(
                    f"{self.base_url}/v1/messages", headers=self._headers(), json=payload
                )
            else:
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.0,
                    "max_tokens": 700,
                    "seed": get_settings().llm_seed,
                }
                response = await client.post(
                    f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
                )
        if response.status_code >= 400:
            raise LLMProviderError(f"API HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        if self.is_anthropic:
            return self._parse_anthropic(data)
        return self._parse_openai(data)

    def _parse_openai(self, data: dict[str, Any]) -> ProviderResponse:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "") or ""
        calls = message.get("tool_calls") or []
        tool_call = None
        if calls:
            function = calls[0].get("function", {})
            call = normalize_tool_payload(
                {"name": function.get("name"), "arguments": function.get("arguments")}
            )
            if call:
                tool_call = ToolCall(name=call["name"], arguments=call["arguments"], reasoning=content)
        if tool_call is None:
            parsed = extract_json(content)
            call = normalize_tool_payload(parsed)
            if call:
                tool_call = ToolCall(name=call["name"], arguments=call["arguments"])
        usage = data.get("usage", {}) or {}
        return ProviderResponse(
            text=content,
            tool_call=tool_call,
            model=data.get("model", self.model),
            provider=self.name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            raw=data,
        )

    def _parse_anthropic(self, data: dict[str, Any]) -> ProviderResponse:
        text_parts: list[str] = []
        tool_call = None
        for block in data.get("content", []) or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use" and tool_call is None:
                tool_call = ToolCall(
                    name=block.get("name", ""),
                    arguments=block.get("input", {}) or {},
                    reasoning="".join(text_parts),
                )
        if tool_call is None:
            parsed = extract_json("".join(text_parts))
            call = normalize_tool_payload(parsed)
            if call:
                tool_call = ToolCall(name=call["name"], arguments=call["arguments"])
        usage = data.get("usage", {}) or {}
        return ProviderResponse(
            text="".join(text_parts),
            tool_call=tool_call,
            model=data.get("model", self.model),
            provider=self.name,
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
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
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if self.is_anthropic:
                payload = {
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "system": system,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                }
                response = await client.post(
                    f"{self.base_url}/v1/messages", headers=self._headers(), json=payload
                )
                if response.status_code >= 400:
                    raise LLMProviderError(f"Anthropic HTTP {response.status_code}: {response.text[:300]}")
                data = response.json()
                text = "".join(
                    block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
                )
                usage = data.get("usage", {}) or {}
                return ProviderResponse(
                    text=text,
                    model=self.model,
                    provider=self.name,
                    prompt_tokens=int(usage.get("input_tokens", 0)),
                    completion_tokens=int(usage.get("output_tokens", 0)),
                    raw=data,
                )
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": get_settings().llm_seed,
            }
            response = await client.post(
                f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
            )
        if response.status_code >= 400:
            raise LLMProviderError(f"API HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        text = choice.get("message", {}).get("content", "") or ""
        usage = data.get("usage", {}) or {}
        return ProviderResponse(
            text=text,
            model=data.get("model", self.model),
            provider=self.name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            raw=data,
        )
