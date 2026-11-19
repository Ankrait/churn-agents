"""Подготовка подвыборок датасета для ablation-оценки."""
from __future__ import annotations


import argparse
from pathlib import Path

import pandas as pd

from backend.core.config import get_settings
from backend.evaluation.runner import _prepare_dataset
from backend.utils.console import force_utf8


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="Создание подвыборок для оценки")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--target", type=str, default="churn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_dirs()
    dataset = Path(args.dataset) if args.dataset else settings.sample_dataset
    if not dataset.exists():
        raise SystemExit(f"Датасет не найден: {dataset}")
    total = len(pd.read_csv(dataset))
    print(f"Исходный датасет: {dataset} ({total} строк)")
    for fraction in args.fractions:
        path = _prepare_dataset(dataset, fraction, args.seed, args.target, args.max_rows)
        rows = len(pd.read_csv(path))
        print(f"  {fraction:>4.1f} → {path} ({rows} строк)")


if __name__ == "__main__":
    main()
