"""Вспомогательные функции провайдеров."""
from __future__ import annotations

import json
import re
from typing import Any, Optional


def extract_json(text: str) -> Optional[dict[str, Any]]:
    """Извлекает первый JSON-объект из текста (включая ```json ... ```)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        start = candidate.find("{")
        while start != -1:
            depth = 0
            for idx in range(start, len(candidate)):
                char = candidate[idx]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            value = json.loads(candidate[start : idx + 1])
                            if isinstance(value, dict):
                                return value
                        except json.JSONDecodeError:
                            break
            start = candidate.find("{", start + 1)
    return None


def normalize_tool_payload(payload: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not payload:
        return None
    name = payload.get("name") or payload.get("tool") or payload.get("tool_name")
    arguments = payload.get("arguments") or payload.get("args") or payload.get("parameters") or {}
    if name is None and isinstance(arguments, dict):
        name = arguments.get("name")
    if not name:
        return None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    return {"name": str(name), "arguments": arguments if isinstance(arguments, dict) else {}}
