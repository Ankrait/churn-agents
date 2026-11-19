"""Генерация JSONL-файла базы знаний (1000+ кейсов).

Пример:
    python -m scripts.generate_knowledge_base --count 1200 --out data/import/knowledge_base.jsonl
"""
from __future__ import annotations


import argparse
import json
from pathlib import Path

from backend.core.config import get_settings
from backend.data.knowledge_base import generate_knowledge_cases, knowledge_stats
from backend.utils.console import force_utf8


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Генерация базы знаний проекта")
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tabular-share", type=float, default=0.88)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    settings = get_settings()
    output = Path(args.out) if args.out else settings.import_dir / "knowledge_base.jsonl"
    if not output.is_absolute():
        output = settings.base_dir / output
    output.parent.mkdir(parents=True, exist_ok=True)

    cases = generate_knowledge_cases(
        count=args.count, seed=args.seed, tabular_share=args.tabular_share
    )
    with output.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")

    stats = knowledge_stats(cases)
    print(f"Сохранено: {output}")
    print(f"Кейсов: {stats['cases']}")
    print(f"Типы задач: {stats['task_types']}")
    print("Модели:")
    for model, count in sorted(stats["models"].items(), key=lambda item: -item[1]):
        print(f"  {model}: {count}")


if __name__ == "__main__":
    main()
