"""Асинхронные утилиты: retry-декоратор и безопасный gather."""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from typing import Any, Awaitable, Callable, Iterable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 1.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Повторяет async-функцию при исключениях с линейной/экспоненциальной задержкой."""

    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        if not inspect.iscoroutinefunction(func):
            raise TypeError("retry поддерживает только async-функции")

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            last_error: BaseException | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203
                    last_error = exc
                    if attempt >= max_attempts:
                        break
                    wait = delay * (backoff ** (attempt - 1))
                    logger.warning(
                        "retry_attempt_failed",
                        extra={"extra_fields": {"func": func.__name__, "attempt": attempt, "wait": wait, "error": str(exc)[:300]}},
                    )
                    await asyncio.sleep(wait)
            assert last_error is not None
            raise last_error

        return wrapper

    return decorator


async def gather_limited(
    coros: Iterable[Awaitable[T]], limit: int = 4
) -> list[T | BaseException]:
    """Gather с семафором: одна упавшая задача не валит остальные."""
    semaphore = asyncio.Semaphore(max(1, limit))

    async def _run(coro: Awaitable[T]) -> T:
        async with semaphore:
            return await coro

    return list(await asyncio.gather(*(_run(c) for c in coros), return_exceptions=True))
