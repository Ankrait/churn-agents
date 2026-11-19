"""Сквозное логирование вызовов LLM в таблицу llm_calls."""
from __future__ import annotations

import hashlib
from typing import Optional

from backend.db import repositories as repo
from backend.db.session import get_session_factory
from backend.utils.logging import get_logger

logger = get_logger(__name__)

try:  # Точный подсчёт токенов, если доступен токенизатор
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # noqa: BLE001 pragma: no cover
    _ENCODER = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENCODER is not None:
        try:
            return len(_ENCODER.encode(text))
        except Exception:  # noqa: BLE001
            pass
    return max(1, len(text) // 4)


def text_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()


async def log_llm_call(
    *,
    request_id: str,
    agent_name: str,
    model_name: str,
    provider: str,
    prompt: str,
    response_text: str,
    latency_ms: float,
    status: str = "ok",
    error: Optional[str] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
) -> None:
    try:
        factory = get_session_factory()
        async with factory() as session:
            await repo.add_llm_call(
                session,
                request_id=request_id or "unknown",
                agent_name=agent_name,
                model_name=model_name,
                provider=provider,
                prompt_hash=text_hash(prompt),
                response_hash=text_hash(response_text),
                tokens_prompt=prompt_tokens if prompt_tokens is not None else count_tokens(prompt),
                tokens_completion=(
                    completion_tokens if completion_tokens is not None else count_tokens(response_text)
                ),
                latency_ms=latency_ms,
                status=status,
                error=error,
            )
    except Exception as exc:  # noqa: BLE001 — логирование не должно ломать задачу
        logger.warning("llm_call_log_failed: %s", exc)
