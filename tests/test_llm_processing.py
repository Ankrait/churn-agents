"""Тесты очистки и разбора ответов LLM."""
from __future__ import annotations

from backend.utils.llm_processing import (
    clean_llm_text,
    extract_json_objects,
    extract_number,
    extract_score,
    json_safe,
    normalize_whitespace,
    parse_bullet_list,
    parse_json,
    sanitize_for_prompt,
    strip_code_fences,
    truncate,
)


def test_strip_code_fences_and_clean() -> None:
    raw = "```json\n{\"a\": 1}\n```"
    assert strip_code_fences(raw) == '{"a": 1}'
    assert strip_code_fences("plain text") == "plain text"
    assert "мусорных" not in clean_llm_text("Ответ.\n\n\n\nЕщё.")
    assert normalize_whitespace("  a   b  ") == "a b"


def test_extract_json_objects_with_nested_and_strings() -> None:
    text = (
        'Преамбула {"score": 8, "nested": {"x": "}"}, "list": [1, 2]} '
        'и ещё {"score": 4}'
    )
    objects = extract_json_objects(text)
    assert len(objects) == 2
    assert objects[0]["nested"]["x"] == "}"
    assert objects[1]["score"] == 4


def test_extract_json_objects_handles_broken() -> None:
    assert extract_json_objects("{broken: }") == []
    assert extract_json_objects("") == []


def test_parse_json_with_fallback() -> None:
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json("text before {\"b\": 2} after") == {"b": 2}
    assert parse_json("no json", default={"fallback": True}) == {"fallback": True}
    assert parse_json("no json") is None


def test_numbers_and_scores() -> None:
    assert extract_number("точность = 0,72") == 0.72
    assert extract_number("нет числа", default=-1.0) == -1.0
    assert extract_score("score: 8.5/10") == 8.5
    assert extract_score("Оценка = 7") == 7.0
    assert extract_score('{"score": 9.1}') == 9.1
    assert extract_score("ничего") is None


def test_bullets_truncate_sanitize() -> None:
    assert parse_bullet_list("- один\n- два\n1. три") == ["один", "два", "три"]
    assert parse_bullet_list("- a\n- b\n- c", limit=2) == ["a", "b"]
    assert parse_bullet_list("a\nb\nc") == []
    assert truncate("abcdef", 4) == "abc…"
    assert truncate("abc", 10) == "abc"
    assert "\x00" not in sanitize_for_prompt("a\x00b")
    assert len(sanitize_for_prompt("x" * 100, limit=10)) <= 10


def test_json_safe_converts_unknown() -> None:
    class Custom:
        def __str__(self) -> str:
            return "custom"

    assert json_safe({"a": Custom(), "b": float("nan")})["a"] == "custom"
    assert json_safe(float("inf")) is None
    assert json_safe([1, "x", None]) == [1, "x", None]
