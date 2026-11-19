"""Per-loop httpx.AsyncClient.

Нельзя переиспользовать AsyncClient между event loop'ами FastAPI, Celery и
eval-скриптов: пул соединений привязан к loop'у. Реестр под WeakKeyDictionary
даёт один клиент на loop и автоматически освобождает запись вместе с loop'ом.
"""
from __future__ import annotations

import asyncio
import threading
import weakref
from typing import Optional

import httpx

from backend.core.config import get_settings

_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = (
    weakref.WeakKeyDictionary()
)
_lock = threading.Lock()


def get_http_client(timeout: Optional[float] = None) -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    with _lock:
        client = _clients.get(loop)
        if client is None or client.is_closed:
            settings = get_settings()
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(timeout or settings.llm_timeout, connect=10.0),
                limits=httpx.Limits(max_connections=50, max_keepalive_connections=10),
            )
            _clients[loop] = client
        return client


def get_ollama_client() -> httpx.AsyncClient:
    return get_http_client()


async def close_ollama_clients() -> None:
    with _lock:
        clients = list(_clients.values())
        _clients.clear()
    for client in clients:
        if not client.is_closed:
            await client.aclose()
