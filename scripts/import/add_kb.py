"""Импорт кейсов базы знаний из JSONL с расчётом PCA-эмбеддингов.

Скрипт идемпотентен по `case_id`. Если файла нет, кейсы генерируются заново.
Эмбеддинги считаются для табличных кейсов обученным `DatasetEmbedder`;
для временных рядов сохраняется пустой вектор, и они находятся через BM25.

Пример:
    python -m scripts.import.add_kb
    python -m scripts.import.add_kb --regenerate --count 1200 --replace
"""
from __future__ import annotations


import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.config import get_settings
from backend.data.embeddings import DatasetEmbedder
from backend.data.knowledge_base import generate_knowledge_cases, knowledge_stats
from backend.db import repositories as repo
from backend.db.session import get_session_factory, init_db
from backend.retrieval.service import retrieval_service
from backend.utils.logging import get_logger
from backend.utils.console import force_utf8

logger = get_logger(__name__)


def _load_cases(path: Path, regenerate: bool, count: int, seed: int) -> list[dict[str, Any]]:
    if regenerate or not path.exists():
        cases = generate_knowledge_cases(count=count, seed=seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for case in cases:
                stream.write(json.dumps(case, ensure_ascii=False) + "\n")
        return cases
    cases = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _attach_embeddings(cases: list[dict[str, Any]]) -> int:
    tabular = [case for case in cases if case.get("task_type") == "tabular"]
    if not tabular:
        return 0
    settings = get_settings()
    if DatasetEmbedder.exists():
        try:
            embedder = DatasetEmbedder.load()
            expected = len(tabular[0]["features_json"])
            if len(embedder.keys) != expected:
                logger.warning(
                    "embedder_dim_mismatch: переобучение на %s кейсах", len(tabular)
                )
                embedder = DatasetEmbedder(dim=settings.fingerprint_dim).fit(
                    [case["features_json"] for case in tabular]
                )
                embedder.save()
        except Exception as exc:  # noqa: BLE001
            logger.warning("embedder_load_failed: %s", exc)
            embedder = DatasetEmbedder(dim=settings.fingerprint_dim).fit(
                [case["features_json"] for case in tabular]
            )
            embedder.save()
    else:
        embedder = DatasetEmbedder(dim=settings.fingerprint_dim).fit(
            [case["features_json"] for case in tabular]
        )
        embedder.save()

    vectors = embedder.transform([case["features_json"] for case in tabular])
    vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)
    for case, vector in zip(tabular, vectors):
        case["embedding_json"] = [round(float(value), 6) for value in vector]
    for case in cases:
        if case.get("task_type") != "tabular":
            case["embedding_json"] = []
    return int(vectors.shape[1])


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    await init_db()
    path = Path(args.file) if args.file else settings.import_dir / "knowledge_base.jsonl"
    if not path.is_absolute():
        path = settings.base_dir / path

    cases = _load_cases(path, regenerate=args.regenerate, count=args.count, seed=args.seed)
    dimensions = _attach_embeddings(cases)
    async with get_session_factory()() as session:
        added = await repo.insert_knowledge_cases(session, cases, replace=args.replace)
        total = await repo.count_knowledge_base(session)
    retrieval_service.invalidate()

    stats = knowledge_stats(cases)
    print(f"Файл: {path}")
    print(f"Кейсов в файле: {len(cases)} ({stats['task_types']})")
    print(f"Размерность эмбеддинга: {dimensions}")
    print(f"Добавлено: {added}")
    print(f"Всего в базе: {total}")


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Импорт базы знаний проекта")
    parser.add_argument("--file", type=str, default="")
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate", action="store_true", help="перегенерировать JSONL")
    parser.add_argument("--replace", action="store_true", help="очистить таблицу перед импортом")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
