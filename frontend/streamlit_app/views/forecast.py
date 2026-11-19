"""Запуск прогноза оттока и просмотр результата."""
from __future__ import annotations

import time
from typing import Any, Optional

import pandas as pd
import streamlit as st

import common

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "log_loss": "Log-loss",
}


def _load_datasets() -> list[dict[str, Any]]:
    try:
        return common.api_get("/datasets")["items"]
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return []


def render() -> None:
    st.title("📈 Прогноз оттока клиентов")
    st.caption("Агентный пайплайн сам подготовит данные, выберет модель и проверит качество.")

    datasets = _load_datasets()
    _render_uploader()
    if datasets:
        datasets = _load_datasets()

    choices = {f"{item['name']} · {item['source']}": item["path"] for item in datasets}
    with st.form("forecast_form"):
        left, right = st.columns(2)
        with left:
            selected = st.selectbox(
                "Датасет",
                options=list(choices) or ["Нет доступных датасетов"],
                disabled=not choices,
            )
            manual_path = st.text_input(
                "Или путь вручную (относительно data/)",
                placeholder="samples/churn.csv",
            )
            target = st.text_input("Целевая колонка", value="churn")
            task_type = st.selectbox("Тип задачи", ["tabular", "timeseries"])
        with right:
            eval_mode = st.selectbox(
                "Режим ablation",
                ["full", "baseline", "kb_glossary", "rag_bm25", "rag_hybrid", "agents_only", "rag_hybrid_critic", "rag_hybrid_editor"],
                index=0,
            )
            threshold = st.slider("Порог вероятности", 0.05, 0.95, 0.5, 0.05)
            allow_hitl = st.checkbox("Разрешить HITL при низкой уверенности", value=False)
            async_mode = st.checkbox("Выполнять в фоне", value=False)
            force = st.checkbox("Игнорировать кэш", value=True)

        submitted = st.form_submit_button("🚀 Запустить прогноз", use_container_width=True)

    if not submitted:
        _render_help()
        return

    dataset_path = manual_path.strip() or (choices.get(selected) if choices else "")
    if not dataset_path:
        st.error("Выберите датасет или укажите путь.")
        return

    payload = {
        "dataset_path": dataset_path,
        "target_column": target.strip() or None,
        "task_type": task_type,
        "eval_mode": eval_mode,
        "threshold": threshold,
        "allow_hitl": allow_hitl,
        "async_mode": async_mode,
        "force": force,
    }
    if async_mode:
        _run_async(payload)
    else:
        _run_sync(payload)


def _run_sync(payload: dict[str, Any]) -> None:
    with st.spinner("Агенты работают: подготовка данных, обучение, проверка…"):
        try:
            result = common.api_post("/predict", json=payload, timeout=1800)
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
            return
    st.success(f"Задача {result['task_id']} завершена: {result['status']}")
    if result.get("cached"):
        st.info("Результат взят из кэша.")
    _render_result(result.get("report") or {}, result.get("state") or {})


def _run_async(payload: dict[str, Any]) -> None:
    try:
        queued = common.api_post("/predict", json=payload, timeout=120)
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    task_id = queued["task_id"]
    if not queued.get("queued"):
        st.success(f"Задача {task_id} завершена: {queued['status']}")
        _render_result(queued.get("report") or {}, queued.get("state") or {})
        return

    st.info(f"Задача {task_id} поставлена в очередь.")
    placeholder = st.empty()
    detail: Optional[dict[str, Any]] = None
    for _ in range(600):
        try:
            detail = common.api_get(f"/tasks/{task_id}")
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
            return
        placeholder.info(f"Статус: **{detail['status']}**")
        if detail["status"] in {"completed", "failed", "waiting_for_human"}:
            break
        time.sleep(2)
    placeholder.empty()
    if detail is None:
        st.warning("Не удалось получить состояние задачи.")
        return
    if detail["status"] == "failed":
        st.error(f"Задача завершилась ошибкой: {detail.get('error')}")
        return
    if detail["status"] == "waiting_for_human":
        st.warning("Задача ожидает решения человека на странице HITL.")
        return
    st.success(f"Задача {task_id} завершена.")
    _render_result(detail.get("report") or {}, {})


def _render_uploader() -> None:
    with st.expander("Загрузить свой CSV/XLSX/Parquet"):
        if not common.current_user():
            st.caption("Загрузка доступна после входа с ролью editor или admin.")
            return
        file = st.file_uploader(
            "Файл с данными",
            type=["csv", "xlsx", "xls", "parquet"],
            accept_multiple_files=False,
        )
        if file is not None and st.button("Загрузить файл"):
            try:
                result = common.request(
                    "POST",
                    "/datasets/upload",
                    files={"file": (file.name, file.getvalue(), "application/octet-stream")},
                    timeout=300,
                )
            except Exception as exc:  # noqa: BLE001
                common.show_error(exc)
            else:
                st.success(f"Файл загружен: `{result['path']}`")
                st.rerun()


def _render_result(report: dict[str, Any], state: dict[str, Any]) -> None:
    metrics = report.get("metrics") or state.get("metrics") or {}
    if metrics:
        cards = st.columns(min(5, len(metrics)))
        index = 0
        for key, label in METRIC_LABELS.items():
            if key in metrics:
                value = metrics[key]
                cards[index % len(cards)].metric(label, f"{value:.4f}")
                index += 1

    supervisor = report.get("supervisor") or {}
    critic = report.get("critic") or {}
    model = report.get("selected_model") or state.get("model_type") or "—"
    st.markdown(
        f"**Модель:** `{model}` · **Режим:** `{report.get('eval_mode') or state.get('eval_mode')}` · "
        f"**Critic:** {critic.get('score', '—')} · "
        f"**Бюджет итераций:** {supervisor.get('budget', state.get('budget', 0))} · "
        f"**Остановка:** {supervisor.get('stopped_reason') or state.get('stopped_reason') or '—'}"
    )

    parameters = report.get("parameters") or {}
    if parameters:
        st.caption(f"Гиперпараметры: `{parameters}`")
    threshold = report.get("threshold")
    if threshold is not None:
        st.caption(f"Порог решения: {threshold}")

    rag_cases = report.get("rag_cases") or []
    if rag_cases:
        with st.expander(f"Похожие кейсы из базы знаний ({len(rag_cases)})"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "case_id": case.get("case_id"),
                            "модель": case.get("best_model"),
                            "F1": (case.get("metrics") or {}).get("f1"),
                            "описание": case.get("description"),
                        }
                        for case in rag_cases
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    reasoning = report.get("reasoning_log") or []
    if reasoning:
        with st.expander(f"Шаги агентов ({len(reasoning)})"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "агент": item.get("agent") or item.get("agent_name"),
                            "шаг": item.get("step"),
                            "решение": item.get("decision") or item.get("output_summary"),
                            "статус": item.get("status"),
                            "мс": item.get("latency_ms"),
                        }
                        for item in reasoning
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    if report:
        common.download_json(
            "Скачать отчёт JSON",
            report,
            f"forecast_{report.get('task_id', 'report')}.json",
        )


def _render_help() -> None:
    st.divider()
    st.subheader("Как это работает")
    st.markdown(
        "1. **DataAnalyst** изучает таблицу: типы признаков, пропуски, дисбаланс классов.\n"
        "2. **ModelSelector** через RAG находит похожие кейсы и выбирает модель.\n"
        "3. **Validator** проверяет качество и устойчивость метрик.\n"
        "4. **Critic** выставляет оценку 0–10 и предлагает правки.\n"
        "5. **Editor** корректирует гиперпараметры либо откатывает изменение.\n\n"
        "Режим `full` включает все механизмы; `baseline` — только LLM-выбор модели."
    )
