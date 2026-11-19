"""Генерация синтетического датасета оттока клиентов.

Пример:
    python -m scripts.generate_data --rows 5000 --out data/import/churn.csv
"""
from __future__ import annotations


import argparse
from pathlib import Path

from backend.core.config import get_settings
from backend.data.synthetic import generate_churn_dataframe
from backend.utils.console import force_utf8


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Генерация датасета churn")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    settings = get_settings()
    output = Path(args.out) if args.out else settings.sample_dataset
    if not output.is_absolute():
        output = settings.base_dir / output
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_churn_dataframe(rows=args.rows, seed=args.seed)
    frame.to_csv(output, index=False)
    print(f"Сохранено: {output}")
    print(f"Строк: {len(frame)}, признаков: {frame.shape[1] - 1}, доля оттока: {frame['churn'].mean():.3f}")


if __name__ == "__main__":
    main()
