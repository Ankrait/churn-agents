"""Локальный HuggingFace CausalLM-провайдер (опционально)."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

from backend.core.config import get_settings
from backend.core.llm.providers.base import BaseLLMProvider, LLMProviderError, ProviderResponse
from backend.core.llm.providers.utils import extract_json, normalize_tool_payload
from backend.core.models import ToolCall


class HFProvider(BaseLLMProvider):
    name = "hf"

    def __init__(self, model_name: str):
        self.model = model_name
        self._pipeline: Any = None

    def _load(self) -> Any:
        if self._pipeline is None:
            try:
                from transformers import pipeline
            except ImportError as exc:  # pragma: no cover
                raise LLMProviderError("transformers не установлен (pip install .[llm])") from exc
            self._pipeline = pipeline(
                "text-generation",
                model=self.model,
                device_map="auto",
                torch_dtype="auto",
            )
        return self._pipeline

    def _generate_sync(
        self, system: str, prompt: str, max_new_tokens: int, temperature: float
    ) -> str:
        pipe = self._load()
        seed = get_settings().llm_seed
        if temperature <= 0:
            try:
                import torch  # type: ignore

                torch.manual_seed(seed)
            except Exception:  # noqa: BLE001
                pass
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        output = pipe(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            return_full_text=False,
        )
        generated = output[0]["generated_text"]
        if isinstance(generated, list):
            generated = generated[-1].get("content", "")
        return str(generated)

    async def complete(
        self,
        system: str,
        prompt: str,
        metadata: Optional[dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> ProviderResponse:
        text = await asyncio.to_thread(self._generate_sync, system, prompt, max_tokens, temperature)
        return ProviderResponse(
            text=text,
            model=self.model,
            provider=self.name,
            prompt_tokens=max(1, len(system + prompt) // 4),
            completion_tokens=max(1, len(text) // 4),
        )

    async def tool_call(
        self,
        system: str,
        prompt: str,
        tools: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        catalog = json.dumps(tools, ensure_ascii=False)
        full_prompt = (
            f"{prompt}\n\nДоступные инструменты (JSON Schema):\n{catalog}\n\n"
            "Верни СТРОГО JSON вида "
            '{"tool": "<имя инструмента>", "arguments": {...}, "reasoning": "<кратко>"}.'
        )
        response = await self.complete(system, full_prompt, metadata, temperature=0.0, max_tokens=500)
        parsed = extract_json(response.text)
        call = normalize_tool_payload(parsed)
        if not call:
            raise LLMProviderError("HF-модель не вернула корректный JSON tool call")
        response.tool_call = ToolCall(
            name=call["name"],
            arguments=call["arguments"],
            reasoning=(parsed or {}).get("reasoning", ""),
        )
        return response
