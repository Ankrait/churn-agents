"""Полная инициализация проекта: БД, датасет, глоссарий, база знаний, админ.

Скрипт идемпотентен: повторный запуск не дублирует записи и не перезаписывает
существующие файлы без необходимости.

Пример:
    python -m scripts.bootstrap
    python -m scripts.bootstrap --rows 5000 --cases 1200 --skip-kb
"""
from __future__ import annotations


import argparse
import asyncio
import importlib
import shutil

from backend.core.config import get_settings
from backend.core.constants import DEFAULT_ADMIN_EMAIL, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME
from backend.data.glossary_data import glossary_entries
from backend.data.synthetic import ensure_sample_dataset
from backend.db import repositories as repo
from backend.db.session import get_session_factory, init_db
from backend.utils.security import hash_password
from backend.utils.console import force_utf8


async def _seed_glossary() -> tuple[int, int]:
    async with get_session_factory()() as session:
        added = await repo.upsert_glossary(session, glossary_entries())
        total = await repo.count_glossary(session)
    return added, total


async def _seed_admin() -> str:
    async with get_session_factory()() as session:
        existing = await repo.get_user_by_email(session, DEFAULT_ADMIN_EMAIL)
        if existing is not None:
            return f"уже существует ({existing.role})"
        await repo.create_user(
            session,
            email=DEFAULT_ADMIN_EMAIL,
            username=DEFAULT_ADMIN_USERNAME,
            hashed_password=hash_password(DEFAULT_ADMIN_PASSWORD),
            role="admin",
        )
    return "создан"


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    await init_db()
    print("1/5 База данных инициализирована")

    sample = ensure_sample_dataset(rows=args.rows, seed=args.seed)
    import_dataset = settings.import_dir / "churn.csv"
    if not import_dataset.exists():
        shutil.copyfile(sample, import_dataset)
    print(f"2/5 Датасет: {sample} (копия для импорта: {import_dataset})")

    if not args.skip_glossary:
        added, total = await _seed_glossary()
        print(f"3/5 Глоссарий: добавлено {added}, всего {total}")
    else:
        print("3/5 Глоссарий: пропущен")

    if not args.skip_kb:
        add_kb = importlib.import_module("scripts.import.add_kb")
        _load_cases = add_kb._load_cases
        _attach_embeddings = add_kb._attach_embeddings

        cases = _load_cases(
            settings.import_dir / "knowledge_base.jsonl",
            regenerate=args.regenerate_kb,
            count=args.cases,
            seed=args.seed,
        )
        dimensions = _attach_embeddings(cases)
        async with get_session_factory()() as session:
            added = await repo.insert_knowledge_cases(session, cases, replace=args.regenerate_kb)
            total = await repo.count_knowledge_base(session)
        print(f"4/5 База знаний: добавлено {added}, всего {total}, эмбеддинг {dimensions}")
    else:
        print("4/5 База знаний: пропущена")

    status = await _seed_admin()
    print(f"5/5 Администратор {DEFAULT_ADMIN_EMAIL}: {status}")
    print(
        "Готово. Учётные данные по умолчанию: "
        f"{DEFAULT_ADMIN_EMAIL} / {DEFAULT_ADMIN_PASSWORD} (смените пароль в продакшене)"
    )


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Инициализация проекта MFL")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--cases", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-glossary", action="store_true")
    parser.add_argument("--skip-kb", action="store_true")
    parser.add_argument("--regenerate-kb", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
