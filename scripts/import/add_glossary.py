"""Идемпотентный импорт глоссария (500+ терминов) в базу данных.

Пример:
    python -m scripts.import.add_glossary
    python -m scripts.import.add_glossary --reset
"""
from __future__ import annotations


import argparse
import asyncio

from sqlalchemy import delete

from backend.data.glossary_data import glossary_entries
from backend.db import repositories as repo
from backend.db.models import Glossary
from backend.db.session import get_session_factory, init_db
from backend.utils.console import force_utf8


async def run(reset: bool) -> None:
    await init_db()
    entries = glossary_entries()
    async with get_session_factory()() as session:
        if reset:
            await session.execute(delete(Glossary))
            await session.commit()
        added = await repo.upsert_glossary(session, entries)
        total = await repo.count_glossary(session)
    print(f"Терминов в файле: {len(entries)}")
    print(f"Добавлено: {added}")
    print(f"Всего в базе: {total}")


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Импорт глоссария проекта")
    parser.add_argument("--reset", action="store_true", help="удалить существующие записи")
    args = parser.parse_args()
    asyncio.run(run(reset=args.reset))


if __name__ == "__main__":
    main()
