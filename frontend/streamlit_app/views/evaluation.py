"""Ablation-оценка восьми режимов пайплайна."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common

ALL_MODES = [
    "baseline",
    "kb_glossary",
    "rag_bm25",
    "rag_hybrid",
    "agents_only",
    "rag_hybrid_critic",
    "rag_hybrid_editor",
    "full",
]


def render() -> None:
    st.title("🔬 Ablation-оценка")
    st.caption(
        "Сравнение вклада RAG, Critic и Editor при разных долях обучающих данных. "
        "Полный прогон на 8 режимах может занять несколько минут."
    )

    datasets = _datasets()
    with st.form("eval_form"):
        left, right = st.columns(2)
        with left:
            modes = st.multiselect("Режимы", ALL_MODES, default=ALL_MODES)
            fractions = st.multiselect("Доли данных", [0.1, 0.2, 0.5, 1.0], default=[0.2, 0.5])
        with right:
            repeats = st.slider("Повторов на конфигурацию", 1, 5, 1)
            max_rows = st.number_input("Максимум строк (0 — весь датасет)", 0, 50000, 2000, 500)
            dataset = st.selectbox("Датасет", datasets) if datasets else st.text_input(
                "Путь к датасету", value="data/samples/churn.csv"
            )
            target = st.text_input("Целевая колонка", value="churn")
        sync_col, async_col = st.columns(2)
        run_sync = sync_col.form_submit_button("Запустить и дождаться", use_container_width=True)
        run_async = async_col.form_submit_button("Запустить в фоне", use_container_width=True)

    if run_sync or run_async:
        if not modes or not fractions:
            st.error("Выберите хотя бы один режим и одну долю данных.")
        else:
            payload = {
                "modes": modes,
                "data_fractions": fractions,
                "repeats": repeats,
                "max_rows": int(max_rows) or None,
                "dataset_path": dataset if isinstance(dataset, str) else None,
                "target_column": target or None,
            }
            if run_async:
                _run_async(payload)
            else:
                _run_sync(payload)

    st.divider()
    _render_history()
    _render_jobs()


def _datasets() -> list[str]:
    try:
        items = common.api_get("/datasets")["items"]
    except Exception:  # noqa: BLE001
        return []
    return [item["path"] for item in items]


def _run_sync(payload: dict) -> None:
    with st.spinner("Выполняется ablation-прогон…"):
        try:
            result = common.api_post("/eval/run", json=payload, timeout=3600)
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
            return
    st.success(f"Прогон {result['run_id']} завершён за {result['duration_seconds']} с.")
    _render_result(result)


def _run_async(payload: dict) -> None:
    try:
        queued = common.api_post("/eval/run/async", json=payload, timeout=60)
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    st.info(f"Задание {queued['job_id']} запущено ({queued.get('backend')}).")
    job = common.poll_job(queued["job_id"])
    if job.get("status") != "completed":
        st.error(f"Задание завершилось со статусом {job.get('status')}: {job.get('error')}")
        return
    result = job.get("result") or {}
    st.success(f"Прогон {result.get('run_id')} завершён.")
    _render_result(result)


def _render_result(result: dict) -> None:
    summary = result.get("summary") or {}
    if summary:
        frame = pd.DataFrame(
            [
                {
                    "Режим": mode,
                    "Запусков": row.get("runs"),
                    "Успех": row.get("success_rate"),
                    "F1": row.get("f1_mean"),
                    "F1 std": row.get("f1_std"),
                    "ROC-AUC": row.get("roc_auc_mean"),
                    "Critic": row.get("critic_mean"),
                    "Итерации": row.get("iterations_mean"),
                    "Секунд": row.get("latency_mean"),
                }
                for mode, row in summary.items()
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
        chart_frame = frame.set_index("Режим")[["F1", "ROC-AUC"]].dropna()
        if not chart_frame.empty:
            st.bar_chart(chart_frame)

    comparisons = result.get("comparisons") or []
    if comparisons:
        st.subheader("Парные сравнения с режимом full")
        st.dataframe(pd.DataFrame(comparisons), use_container_width=True, hide_index=True)
    artifacts = result.get("artifacts")
    if artifacts:
        st.caption(
            f"JSON: `{artifacts.get('json')}` · CSV: `{artifacts.get('csv')}` · "
            f"Markdown: `{artifacts.get('markdown')}`"
        )
    common.download_json(
        "Скачать результаты JSON",
        result,
        f"eval_{result.get('run_id', 'result')}.json",
    )


def _render_history() -> None:
    st.subheader("Сохранённые результаты")
    try:
        payload = common.api_get("/eval/results", params={"limit": 500})
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    items = payload.get("items") or []
    if not items:
        st.info("Результатов пока нет.")
        return
    frame = pd.DataFrame(items)
    frame["f1"] = frame["metrics"].apply(
        lambda value: value.get("f1_mean") if isinstance(value, dict) else None
    )
    frame["roc_auc"] = frame["metrics"].apply(
        lambda value: value.get("roc_auc_mean") if isinstance(value, dict) else None
    )
    frame["critic"] = frame["agent_metrics"].apply(
        lambda value: value.get("critic_mean") if isinstance(value, dict) else None
    )
    st.dataframe(
        frame[["run_id", "mode", "sample_size", "data_fraction", "f1", "roc_auc", "critic", "created_at"]],
        use_container_width=True,
        hide_index=True,
    )
    runs = frame["run_id"].drop_duplicates().tolist()
    chosen = st.selectbox("Сравнить режимы внутри прогона", runs)
    subset = frame[frame["run_id"] == chosen].set_index("mode")[["f1", "roc_auc"]].dropna()
    if not subset.empty:
        st.bar_chart(subset)


def _render_jobs() -> None:
    st.subheader("Фоновые задания")
    try:
        payload = common.api_get("/eval/jobs")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    items = payload.get("items") or []
    if not items:
        st.caption("Фоновых заданий нет.")
        return
    st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
