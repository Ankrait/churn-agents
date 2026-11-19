"""Структурированное логирование: консоль, ротация файлов, ошибки, JSON-опция."""
from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from backend.core.config import get_settings

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
task_id_var: ContextVar[str] = ContextVar("task_id", default="-")

_CONFIGURED = False

_COLORS = {
    "DEBUG": "\033[36m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[41m",
}
_RESET = "\033[0m"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
            "task_id": task_id_var.get(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False, default=str)


class CustomFormatter(logging.Formatter):
    def __init__(self, color: bool = False) -> None:
        super().__init__()
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        rid = request_id_var.get()
        tid = task_id_var.get()
        prefix = f"[{rid}]" if rid != "-" else ""
        if tid != "-":
            prefix += f"[{tid}]"
        level = record.levelname
        if self.color:
            level = f"{_COLORS.get(record.levelname, '')}{level:<8}{_RESET}"
        else:
            level = f"{level:<8}"
        message = f"{self.formatTime(record, '%H:%M:%S')} {level} {prefix:<16} {record.name}: {record.getMessage()}"
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict) and extra:
            message += " | " + json.dumps(extra, ensure_ascii=False, default=str)
        return message


def _daily_path(base: Path) -> Path:
    stamp = time.strftime("%Y%m%d")
    return base.with_name(f"{base.stem}_{stamp}{base.suffix or '.log'}")


def configure_logging(force: bool = False) -> None:
    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(CustomFormatter(color=sys.stdout.isatty()))
    root.addHandler(console)

    log_path = _daily_path(settings.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=10, encoding="utf-8"
    )
    file_handler.setFormatter(JsonFormatter() if settings.log_json else CustomFormatter())
    root.addHandler(file_handler)

    error_path = _daily_path(settings.log_path.with_name("errors.log"))
    error_handler = logging.handlers.RotatingFileHandler(
        error_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(JsonFormatter())
    root.addHandler(error_handler)

    for noisy in (
        "sqlalchemy.engine",
        "httpcore",
        "httpx",
        "transformers",
        "sentence_transformers",
        "huggingface_hub",
        "uvicorn.access",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


setup_logging = configure_logging
