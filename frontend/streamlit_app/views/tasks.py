"""История задач прогнозирования."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common


def render() -> None:
    st.title("🗂️ История задач")
    left, right = st.columns([1, 1])
    limit = left.slider("Сколько задач показать", 10, 200, 50, 10)
    status = right.selectbox(
        "Статус",
        [None, "completed", "failed", "waiting_for_human", "queued", "running"],
        format_func=lambda value: "Все" if value is None else value,
    )

    params = {"limit": limit}
    if status:
        params["status"] = status
    try:
        payload = common.api_get("/tasks", params=params)
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    items = payload.get("items") or []
    if not items:
        st.info("Задач пока нет — запустите прогноз на странице «Прогноз оттока».")
        return

    frame = pd.DataFrame(items)
    frame["created_at"] = pd.to_datetime(frame["created_at"], errors="coerce")
    st.dataframe(
        frame[["id", "title", "status", "task_type", "problem_type", "created_at", "error"]],
        use_container_width=True,
        hide_index=True,
    )

    task_ids = frame["id"].tolist()
    selected = st.selectbox("Подробности задачи", task_ids)
    if not selected:
        return
    try:
        detail = common.api_get(f"/tasks/{selected}")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    st.subheader(detail.get("title") or selected)
    st.caption(
        f"Статус `{detail['status']}` · тип `{detail['task_type']}` · "
        f"датасет `{detail.get('dataset_path')}`"
    )
    if detail.get("error"):
        st.error(detail["error"])

    report = detail.get("report") or {}
    if report:
        metrics = report.get("metrics") or {}
        if metrics:
            columns = st.columns(min(5, len(metrics)))
            for index, (key, value) in enumerate(metrics.items()):
                if isinstance(value, (int, float)):
                    columns[index % len(columns)].metric(key.upper(), f"{value:.4f}")
        st.markdown(
            f"**Модель:** `{report.get('selected_model', '—')}` · "
            f"**Critic:** {(report.get('critic') or {}).get('score', '—')} · "
            f"**Остановка:** {(report.get('supervisor') or {}).get('stopped_reason', '—')}"
        )
        with st.expander("Полный отчёт", expanded=False):
            st.json(report)
        common.download_json("Скачать отчёт", report, f"report_{selected}.json")

    reasoning = detail.get("reasoning_log") or []
    if reasoning:
        st.subheader("Рассуждения")
        st.dataframe(pd.DataFrame(reasoning), use_container_width=True, hide_index=True)
