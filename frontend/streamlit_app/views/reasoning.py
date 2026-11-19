"""Логи рассуждений агентов."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common


def render() -> None:
    st.title("🧠 Рассуждения агентов")
    st.caption("Каждый шаг пайплайна фиксируется: вход, решение, модель, токены и задержка.")

    try:
        tasks = common.api_get("/tasks", params={"limit": 100})["items"]
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    if not tasks:
        st.info("Нет задач для отображения.")
        return

    labels = {f"{item['id']} · {item['title']}": item["id"] for item in tasks}
    selected_label = st.selectbox("Задача", list(labels))
    task_id = labels[selected_label]

    try:
        payload = common.api_get(f"/tasks/{task_id}/reasoning")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    logs = payload.get("logs") or []
    st.metric("Записей", payload.get("count", len(logs)))
    if not logs:
        st.warning("Для этой задачи нет сохранённых шагов.")
        return

    frame = pd.DataFrame(logs)
    agents = sorted(frame["agent_name"].dropna().unique().tolist())
    chosen = st.multiselect("Фильтр по агентам", agents, default=agents)
    if chosen:
        frame = frame[frame["agent_name"].isin(chosen)]
    if frame.empty:
        st.info("Нет записей, удовлетворяющих фильтру.")
        return

    frame["started_at"] = pd.to_datetime(frame["started_at"], errors="coerce")
    st.dataframe(
        frame[
            [
                "agent_name",
                "step",
                "status",
                "model_name",
                "tokens",
                "latency_ms",
                "started_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Задержка по агентам")
    latency = (
        frame.groupby("agent_name")["latency_ms"].sum().sort_values(ascending=False)
    )
    st.bar_chart(latency)

    st.subheader("Детали шага")
    index = st.selectbox(
        "Шаг",
        frame.index,
        format_func=lambda row: (
            f"{frame.loc[row, 'agent_name']} · шаг {frame.loc[row, 'step']} · "
            f"{frame.loc[row, 'status']}"
        ),
    )
    row = frame.loc[index]
    left, right = st.columns(2)
    left.text_area("Вход", value=str(row.get("input_summary") or ""), height=220, disabled=True)
    right.text_area("Выход", value=str(row.get("output_summary") or ""), height=220, disabled=True)
    with st.expander("Параметры шага"):
        st.json(row.get("parameters") or {})

    tree = payload.get("tree")
    if tree:
        with st.expander("Дерево рассуждений"):
            st.json(tree)
