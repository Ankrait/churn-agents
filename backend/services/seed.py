"""Автоматическое заполнение базы при локальном старте приложения."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

from backend.core.config import get_settings
from backend.core.constants import (
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
)
from backend.data.glossary_data import glossary_entries
from backend.db import repositories as repo
from backend.db.session import get_session_factory
from backend.utils.logging import get_logger
from backend.utils.security import get_password_hash

logger = get_logger(__name__)


async def ensure_seed_data() -> None:
    """Идемпотентно создаёт администратора, глоссарий и базу знаний.

    Тяжёлые импорты (1200 кейсов с эмбеддингами) выполняются только если
    соответствующая таблица пуста, а файл `data/import/knowledge_base.jsonl`
    уже сгенерирован скриптом `scripts/bootstrap.py`.
    """
    settings = get_settings()
    factory = get_session_factory()
    async with factory() as session:
        if await repo.count_users(session) == 0:
            await repo.create_user(
                session,
                email=DEFAULT_ADMIN_EMAIL,
                username=DEFAULT_ADMIN_USERNAME,
                hashed_password=get_password_hash(DEFAULT_ADMIN_PASSWORD),
                role="admin",
            )
            logger.warning(
                "default_admin_created: смените пароль %s в продакшене", DEFAULT_ADMIN_EMAIL
            )
        if await repo.count_glossary(session) == 0:
            added = await repo.upsert_glossary(session, glossary_entries())
            logger.info("glossary_seeded", extra={"extra_fields": {"added": added}})
        if await repo.count_knowledge_base(session) == 0:
            kb_file = settings.import_dir / "knowledge_base.jsonl"
            if kb_file.exists():
                try:
                    module = importlib.import_module("scripts.import.add_kb")
                    await module.run(
                        SimpleNamespace(
                            file=str(kb_file),
                            count=1200,
                            seed=42,
                            regenerate=False,
                            replace=False,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 — старт не должен падать
                    logger.warning("knowledge_base_seed_failed: %s", exc)
            else:
                logger.info("knowledge_base_not_seeded: запустите scripts/bootstrap.py")
