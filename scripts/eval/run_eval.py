"""CLI ablation-оценки: 8 режимов × доли данных × повторы.

Примеры:
    python -m scripts.eval.run_eval
    python -m scripts.eval.run_eval --modes full baseline rag_hybrid --fractions 0.2 1.0
    python -m scripts.eval.run_eval --repeats 3 --max-rows 2000 --no-persist
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from backend.core.constants import EVAL_MODES
from backend.db.session import get_session_factory, init_db
from backend.evaluation.runner import EvalConfig, run_evaluation


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ablation-оценка мультиагентного пайплайна")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(EVAL_MODES),
        choices=list(EVAL_MODES),
        help="Режимы оценки (по умолчанию все 8)",
    )
    parser.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[0.1, 0.2, 0.5, 1.0],
        help="Доли данных (0, 1]",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--target", type=str, default="churn")
    parser.add_argument("--no-persist", action="store_true", help="не писать результаты в БД")
    return parser


async def run(args: argparse.Namespace) -> dict:
    await init_db()
    config = EvalConfig(
        modes=args.modes,
        data_fractions=args.fractions,
        repeats=args.repeats,
        seed=args.seed,
        max_rows=args.max_rows,
        dataset_path=args.dataset or None,
        target_column=args.target,
    )
    factory = get_session_factory()
    async with factory() as session:
        result = await run_evaluation(config, session, persist=not args.no_persist)
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args()
    result = asyncio.run(run(args))
    print(f"\nПрогон {result['run_id']} завершён за {result['duration_seconds']} с")
    print(f"Датасет: {result['config']['dataset_path']}")
    print("\nРежим                  Запуски  F1      ROC-AUC  Critic  Latency")
    for mode, row in result["summary"].items():
        f1 = row.get("f1_mean")
        auc = row.get("roc_auc_mean")
        critic = row.get("critic_mean")
        print(
            f"{mode:<22} {row.get('runs', 0):>7}  "
            f"{(f'{f1:.4f}' if f1 is not None else '—'):>7}  "
            f"{(f'{auc:.4f}' if auc is not None else '—'):>7}  "
            f"{(f'{critic:.2f}' if critic is not None else '—'):>6}  "
            f"{row.get('latency_mean', 0.0):>7.2f} с"
        )
    if result.get("artifacts"):
        print("\nАртефакты:")
        for kind, path in result["artifacts"].items():
            print(f"  {kind}: {path}")
    if result.get("comparisons"):
        print("\nПарные сравнения с режимом full:")
        for comparison in result["comparisons"]:
            print(
                f"  {comparison['mode']:<20} dF1={comparison['mean_diff']:+.4f} "
                f"p(t)={comparison.get('t_pvalue', float('nan')):.3e} "
                f"p(W)={comparison.get('wilcoxon_pvalue', float('nan')):.3e}"
            )


if __name__ == "__main__":
    main()
