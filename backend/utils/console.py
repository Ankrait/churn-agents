"""Единая настройка консольного вывода для CLI-скриптов."""
from __future__ import annotations

import sys


def force_utf8() -> None:
    """Переключает stdout/stderr на UTF-8 (актуально для Windows)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            continue
