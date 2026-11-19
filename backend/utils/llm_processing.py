"""Очистка и разбор ответов языковых моделей.

Модели часто добавляют markdown-обёртки, вступления и хвостовые пояснения.
Эти функции приводят ответ к предсказуемому виду и безопасно извлекают JSON
без внешних зависимостей.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

_FENCE_RE = re.compile(r"```(?:json|python|text)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_SCORE_RE = re.compile(r"(?:score|оценка)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", re.IGNORECASE)


def clean_llm_text(text: str) -> str:
    """Убирает markdown-ограждение, управляющие символы и лишние пробелы."""
    if not text:
        return ""
    cleaned = _CONTROL_RE.sub("", str(text))
    fenced = _FENCE_RE.search(cleaned)
    if fenced:
        cleaned = fenced.group(1)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_code_fences(text: str) -> str:
    """Удаляет только ограждение кода, сохраняя текст внутри."""
    if not text:
        return ""
    match = _FENCE_RE.search(text)
    return (match.group(1) if match else text).strip()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Извлекает все корректные JSON-объекты верхнего уровня из текста."""
    if not text:
        return []
    found: list[dict[str, Any]] = []
    index = 0
    length = len(text)
    while index < length:
        start = text.find("{", index)
        if start < 0:
            break
        depth = 0
        in_string = False
        escaped = False
        end = -1
        for position in range(start, length):
            char = text[position]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = position
                    break
        if end < 0:
            break
        chunk = text[start : end + 1]
        try:
            value = json.loads(chunk)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            found.append(value)
        index = end + 1
    return found


def parse_json(text: str, default: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Возвращает первый JSON-объект ответа или `default`."""
    cleaned = strip_code_fences(text)
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    objects = extract_json_objects(cleaned)
    return objects[0] if objects else default


def extract_number(text: str, default: Optional[float] = None) -> Optional[float]:
    """Извлекает первое число, понимая десятичную запятую."""
    match = _NUMBER_RE.search(str(text or ""))
    if not match:
        return default
    try:
        return float(match.group(0).replace(",", "."))
    except ValueError:
        return default


def extract_score(text: str, default: Optional[float] = None) -> Optional[float]:
    """Извлекает числовую оценку из текста или JSON-поля score."""
    parsed = parse_json(text)
    if parsed and parsed.get("score") is not None:
        return extract_number(str(parsed["score"]), default)
    match = _SCORE_RE.search(str(text or ""))
    if match:
        return extract_number(match.group(1), default)
    return default


def parse_bullet_list(text: str, limit: int = 20) -> list[str]:
    """Разбирает маркированный или нумерованный список."""
    items: list[str] = []
    for line in str(text or "").splitlines():
        stripped = line.strip()
        match = re.match(r"^(?:[-*•]|\d+[.)])\s+(.*)$", stripped)
        if match:
            value = match.group(1).strip()
            if value:
                items.append(value)
        if len(items) >= limit:
            break
    return items


def truncate(text: str, limit: int = 500) -> str:
    """Обрезает текст до лимита, добавляя многоточие."""
    value = str(text or "")
    return value if len(value) <= limit else value[: max(0, limit - 1)].rstrip() + "…"


def sanitize_for_prompt(value: Any, limit: int = 2000) -> str:
    """Приводит произвольное значение к безопасной строке для prompt."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = _CONTROL_RE.sub("", text)
    return truncate(text, limit)


def json_safe(value: Any) -> Any:
    """Рекурсивно приводит значение к JSON-совместимому виду."""
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)
