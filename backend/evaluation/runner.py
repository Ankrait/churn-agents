"""Ablation-оценка агентного пайплайна по 8 режимам и долям данных."""
from __future__ import annotations

import asyncio
import csv
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.core.constants import EVAL_MODES
from backend.db import repositories as repo
from backend.services.pipeline import PipelineError, PipelineParams, pipeline_service, resolve_dataset_path
from backend.utils.ids import new_id
from backend.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MODES = ("baseline", "kb_glossary", "rag_bm25", "rag_hybrid", "agents_only", "rag_hybrid_critic", "rag_hybrid_editor", "full")


@dataclass
class EvalConfig:
    modes: list[str] = field(default_factory=lambda: list(DEFAULT_MODES))
    data_fractions: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.5, 1.0])
    repeats: int = 1
    seed: int = 42
    max_rows: Optional[int] = None
    dataset_path: Optional[str] = None
    target_column: Optional[str] = None


def _validate(config: EvalConfig) -> None:
    unknown = [mode for mode in config.modes if mode not in EVAL_MODES]
    if unknown:
        raise PipelineError(f"Неизвестные режимы: {', '.join(unknown)}")
    if not config.modes:
        raise PipelineError("Список режимов пуст")
    if not config.data_fractions:
        raise PipelineError("Список долей данных пуст")
    for fraction in config.data_fractions:
        if not 0.0 < fraction <= 1.0:
            raise PipelineError("Доля данных должна быть в интервале (0, 1]")
    if config.repeats < 1:
        raise PipelineError("Число повторов должно быть не меньше 1")


def _stratified_subset(
    frame: pd.DataFrame, fraction: float, seed: int, target: str
) -> pd.DataFrame:
    if fraction >= 1.0:
        return frame
    if target in frame.columns:
        parts = []
        for _, group in frame.groupby(target, dropna=False):
            take = max(1, int(round(len(group) * fraction)))
            parts.append(group.sample(n=min(take, len(group)), random_state=seed))
        subset = pd.concat(parts, axis=0)
    else:
        subset = frame.sample(frac=fraction, random_state=seed)
    return subset.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _prepare_dataset(
    dataset_path: Path, fraction: float, seed: int, target: str, max_rows: Optional[int]
) -> Path:
    settings = get_settings()
    frame = pd.read_csv(dataset_path)
    if max_rows and len(frame) > max_rows:
        frame = _stratified_subset(frame, max_rows / len(frame), seed, target)
    subset = _stratified_subset(frame, fraction, seed, target)
    if fraction >= 1.0 and (max_rows is None or len(frame) == max_rows):
        return dataset_path
    out_dir = settings.eval_dir / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{max_rows}" if max_rows else ""
    out_path = out_dir / f"{dataset_path.stem}_{int(fraction * 100)}pct{suffix}_s{seed}.csv"
    subset.to_csv(out_path, index=False)
    return out_path


def _extract_metrics(report: dict[str, Any], state) -> dict[str, Any]:
    metrics = dict(report.get("metrics") or state.metrics or {})
    kept = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value is not None
    }
    critic = report.get("critic") or {}
    supervisor = report.get("supervisor") or {}
    return {
        "model": report.get("selected_model") or state.model_type,
        "metrics": kept,
        **{f"metric_{key}": value for key, value in kept.items()},
        "critic_score": critic.get("score"),
        "critic_failed": bool(critic.get("failed")),
        "rag_cases": len(report.get("rag_cases") or []),
        "iterations": int(supervisor.get("iterations", state.iterations) or 0),
        "budget": int(supervisor.get("budget", state.budget) or 0),
        "stopped_reason": supervisor.get("stopped_reason") or state.stopped_reason,
        "llm_tokens": int((report.get("llm") or {}).get("tokens", state.llm_tokens) or 0),
        "reasoning_steps": len(report.get("reasoning_log") or state.reasoning_log or []),
        "status": state.status,
    }


def _mean_std(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    clean = [value for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return None, None
    array = np.asarray(clean, dtype=float)
    return float(array.mean()), float(array.std(ddof=0))


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    modes = sorted({run["mode"] for run in runs})
    metric_keys = sorted(
        {key for run in runs for key in run.get("metrics", {})}
    )
    for mode in modes:
        rows = [run for run in runs if run["mode"] == mode]
        entry: dict[str, Any] = {
            "runs": len(rows),
            "success_rate": round(
                sum(1 for run in rows if run["status"] == "completed") / max(1, len(rows)), 4
            ),
            "latency_mean": float(np.mean([run["latency_seconds"] for run in rows])),
            "critic_mean": _mean_std([run.get("critic_score") for run in rows])[0],
            "llm_tokens_mean": float(np.mean([run.get("llm_tokens", 0) for run in rows])),
            "iterations_mean": float(np.mean([run.get("iterations", 0) for run in rows])),
        }
        for key in metric_keys:
            mean, std = _mean_std([run.get("metrics", {}).get(key) for run in rows])
            if mean is not None:
                entry[f"{key}_mean"] = mean
                entry[f"{key}_std"] = std
        summary[mode] = entry
    return summary


def _paired_comparisons(
    runs: list[dict[str, Any]], reference: str = "full", metric: str = "f1"
) -> list[dict[str, Any]]:
    """Парные тесты Вилкоксона и Стьюдента между `reference` и остальными режимами."""
    by_key: dict[tuple[str, float, int], dict[str, Any]] = {}
    for index, run in enumerate(runs):
        key = (run["mode"], float(run["fraction"]), int(run.get("repeat", 0)))
        values = run.get("metrics", {})
        if metric in values:
            by_key[(run["mode"], key[1], key[2])] = values[metric]
    comparisons: list[dict[str, Any]] = []
    reference_rows = {
        key: value for key, value in by_key.items() if key[0] == reference
    }
    if not reference_rows:
        return comparisons
    for mode in sorted({key[0] for key in by_key}):
        if mode == reference:
            continue
        pairs = [
            (reference_rows[(reference, fraction, repeat)], value)
            for (run_mode, fraction, repeat), value in by_key.items()
            if run_mode == mode and (reference, fraction, repeat) in reference_rows
        ]
        if len(pairs) < 2:
            continue
        base = np.asarray([pair[0] for pair in pairs], dtype=float)
        other = np.asarray([pair[1] for pair in pairs], dtype=float)
        diff = base - other
        entry: dict[str, Any] = {
            "reference": reference,
            "mode": mode,
            "metric": metric,
            "n": int(len(pairs)),
            "mean_reference": float(base.mean()),
            "mean_mode": float(other.mean()),
            "mean_diff": float(diff.mean()),
            "effect_size": float(diff.mean() / diff.std(ddof=1))
            if len(diff) > 1 and diff.std(ddof=1) > 0
            else None,
        }
        try:
            from scipy import stats as scipy_stats

            t_test = scipy_stats.ttest_rel(base, other)
            entry["t_stat"] = float(t_test.statistic)
            entry["t_pvalue"] = float(t_test.pvalue)
            if np.allclose(diff, 0):
                entry["wilcoxon_stat"] = 0.0
                entry["wilcoxon_pvalue"] = 1.0
            else:
                wilcoxon = scipy_stats.wilcoxon(base, other, zero_method="wilcox")
                entry["wilcoxon_stat"] = float(wilcoxon.statistic)
                entry["wilcoxon_pvalue"] = float(wilcoxon.pvalue)
        except Exception as exc:  # noqa: BLE001 — тесты опциональны
            entry["stat_error"] = str(exc)
        comparisons.append(entry)
    return comparisons


def _write_outputs(result: dict[str, Any], settings) -> dict[str, str]:
    run_id = result["run_id"]
    json_path = settings.eval_dir / f"eval_{run_id}.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = settings.eval_dir / f"eval_{run_id}.csv"
    fieldnames = [
        "mode", "fraction", "repeat", "status", "model", "latency_seconds",
        "critic_score", "iterations", "stopped_reason", "llm_tokens",
    ]
    metric_keys = sorted({key for run in result["runs"] for key in run.get("metrics", {})})
    fieldnames.extend(metric_keys)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for run in result["runs"]:
            row = {key: run.get(key) for key in fieldnames if key in run}
            row.update(run.get("metrics", {}))
            writer.writerow(row)
    report_path = settings.report_dir / f"eval_{run_id}_summary.md"
    report_path.write_text(_markdown_summary(result), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(report_path)}


def _markdown_summary(result: dict[str, Any]) -> str:
    lines = [
        f"# Ablation-оценка {result['run_id']}",
        "",
        f"Дата: {result['created_at']}",
        f"Датасет: `{result['config'].get('dataset_path')}`",
        f"Повторов: {result['config'].get('repeats')}",
        "",
        "| Режим | Запусков | F1 (mean) | ROC-AUC (mean) | Critic | Latency, с |",
        "|---|---|---|---|---|---|",
    ]
    for mode, row in result["summary"].items():
        f1 = row.get("f1_mean")
        auc = row.get("roc_auc_mean")
        critic = row.get("critic_mean")
        lines.append(
            "| {mode} | {runs} | {f1} | {auc} | {critic} | {latency:.2f} |".format(
                mode=mode,
                runs=row.get("runs", 0),
                f1=f"{f1:.4f}" if f1 is not None else "—",
                auc=f"{auc:.4f}" if auc is not None else "—",
                critic=f"{critic:.2f}" if critic is not None else "—",
                latency=row.get("latency_mean", 0.0),
            )
        )
    if result.get("comparisons"):
        lines.extend(["", "## Парные сравнения с режимом full", ""])
        lines.append("| Режим | Δ F1 | p (t-test) | p (Wilcoxon) | Эффект |")
        lines.append("|---|---|---|---|---|")
        for comparison in result["comparisons"]:
            lines.append(
                "| {mode} | {diff:+.4f} | {tp} | {wp} | {effect} |".format(
                    mode=comparison["mode"],
                    diff=comparison["mean_diff"],
                    tp=_fmt_p(comparison.get("t_pvalue")),
                    wp=_fmt_p(comparison.get("wilcoxon_pvalue")),
                    effect=(
                        f"{comparison['effect_size']:+.2f}"
                        if comparison.get("effect_size") is not None
                        else "—"
                    ),
                )
            )
    lines.append("")
    return "\n".join(lines)


def _fmt_p(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.2e}" if value < 0.001 else f"{value:.3f}"


async def run_evaluation(
    config: EvalConfig,
    session: AsyncSession,
    *,
    persist: bool = True,
    progress: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    _validate(config)
    settings = get_settings()
    settings.ensure_dirs()
    dataset = resolve_dataset_path(
        config.dataset_path or str(settings.sample_dataset)
    )
    run_id = new_id("run")
    started = time.perf_counter()
    runs: list[dict[str, Any]] = []

    for fraction in config.data_fractions:
        subset_path = _prepare_dataset(
            dataset, fraction, config.seed, config.target_column or "churn", config.max_rows
        )
        sample_size = len(pd.read_csv(subset_path, usecols=[0]))
        for mode in config.modes:
            for repeat in range(config.repeats):
                params = PipelineParams(
                    dataset_path=str(subset_path),
                    target_column=config.target_column,
                    task_type="tabular",
                    eval_mode=mode,
                    title=f"Eval {mode} {fraction} r{repeat}",
                    allow_hitl=False,
                    allow_active_learning=False,
                )
                run_started = time.perf_counter()
                try:
                    state, cached = await pipeline_service.run(
                        session, params, force=True
                    )
                    report = state.final_report or {}
                    record = {
                        "mode": mode,
                        "fraction": float(fraction),
                        "repeat": repeat,
                        "status": state.status,
                        "cached": cached,
                        **_extract_metrics(report, state),
                        "latency_seconds": round(time.perf_counter() - run_started, 3),
                        "task_id": state.task_id,
                    }
                except Exception as exc:  # noqa: BLE001 — сбой режима не должен ронять прогон
                    logger.exception("eval_run_failed mode=%s fraction=%s", mode, fraction)
                    record = {
                        "mode": mode,
                        "fraction": float(fraction),
                        "repeat": repeat,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "metrics": {},
                        "latency_seconds": round(time.perf_counter() - run_started, 3),
                    }
                runs.append(record)
                if progress is not None:
                    progress.append(
                        {"mode": mode, "fraction": fraction, "repeat": repeat, "status": record["status"]}
                    )
                logger.info(
                    "eval_run_completed",
                    extra={
                        "extra_fields": {
                            "mode": mode,
                            "fraction": fraction,
                            "status": record["status"],
                        }
                    },
                )
                await asyncio.sleep(0)

    summary = _aggregate(runs)
    metric = "f1" if any("f1" in run.get("metrics", {}) for run in runs) else "rmse"
    comparisons = _paired_comparisons(runs, reference="full", metric=metric)
    result = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "config": {
            "modes": config.modes,
            "data_fractions": config.data_fractions,
            "repeats": config.repeats,
            "seed": config.seed,
            "max_rows": config.max_rows,
            "dataset_path": str(dataset),
            "target_column": config.target_column,
        },
        "sample_size": sample_size,
        "runs": runs,
        "summary": summary,
        "comparisons": comparisons,
        "progress": progress or [],
    }
    if persist:
        for mode, entry in summary.items():
            await repo.add_evaluation_result(
                session,
                run_id=run_id,
                mode=mode,
                model_name="ensemble",
                sample_size=entry.get("runs", 0),
                data_fraction=float(max(config.data_fractions)),
                horizon=1,
                metrics={
                    key: value
                    for key, value in entry.items()
                    if key.endswith("_mean") or key in {"runs", "success_rate"}
                },
                agent_metrics={
                    "critic_mean": entry.get("critic_mean"),
                    "iterations_mean": entry.get("iterations_mean"),
                    "llm_tokens_mean": entry.get("llm_tokens_mean"),
                },
            )
        result["artifacts"] = _write_outputs(result, settings)
    return result
