"""Построение графика F1/ROC-AUC по CSV-артефакту ablation-оценки.

Пример:
    python -m scripts.eval.plot_results data/artifacts/eval/eval_<run_id>.csv
"""
from __future__ import annotations


import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from backend.core.config import get_settings  # noqa: E402
from backend.utils.console import force_utf8

HIGHLIGHT = ("baseline", "rag_hybrid", "full")


def main() -> None:
    force_utf8()
    parser = argparse.ArgumentParser(description="График результатов ablation")
    parser.add_argument("csv_path", help="Путь к eval_<run_id>.csv")
    parser.add_argument("--output", default="", help="Путь к PNG")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv_path)
    frame = frame[frame["status"] == "completed"]
    average = frame.groupby(["mode", "fraction"], as_index=False)["f1"].mean()

    settings = get_settings()
    output = Path(args.output) if args.output else settings.report_dir / "f1_curve.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for mode, group in average.groupby("mode"):
        group = group.sort_values("fraction")
        axis.plot(
            group["fraction"],
            group["f1"],
            marker="o",
            linewidth=2.2 if mode in HIGHLIGHT else 1.2,
            alpha=1.0 if mode in HIGHLIGHT else 0.45,
            label=mode,
        )
    axis.set_xlabel("Доля обучающих данных")
    axis.set_ylabel("F1")
    axis.set_title("Ablation: F1 в зависимости от объёма данных")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    print(f"Сохранено: {output}")


if __name__ == "__main__":
    main()
