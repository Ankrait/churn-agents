"""Главная страница: состояние системы и быстрый обзор."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common


def render() -> None:
    st.title("📉 MLF Churn Agents")
    st.markdown(
        "Мультиагентная система прогноза оттока клиентов: **DataAnalyst → ModelSelector → "
        "Validator → Critic → Editor** под управлением Supervisor, с RAG по базе из 1200+ кейсов, "
        "HITL и ablation-оценкой восьми режимов."
    )

    health = common.health_snapshot()
    if not health:
        st.warning("Backend недоступен. Запустите `uvicorn backend.api.main:app --reload`.")
        return

    checks = health.get("checks") or {}
    knowledge = checks.get("knowledge_base") if isinstance(checks.get("knowledge_base"), int) else 0
    glossary = checks.get("glossary") if isinstance(checks.get("glossary"), int) else 0
    cache = checks.get("cache") if isinstance(checks.get("cache"), dict) else {}

    columns = st.columns(4)
    columns[0].metric("Статус", health.get("status", "unknown"))
    columns[1].metric("Кейсов в базе знаний", knowledge)
    columns[2].metric("Терминов глоссария", glossary)
    columns[3].metric("Записей в кэше", cache.get("entries", cache.get("total", 0)))

    st.caption(
        f"Версия {health.get('version')} · окружение `{health.get('env')}` · "
        f"LLM `{health.get('provider')}` · векторный бэкенд `{health.get('vector_backend')}` · "
        f"uptime {health.get('uptime_seconds')} с"
    )

    st.subheader("Что можно сделать")
    st.markdown(
        "- **Прогноз оттока** — запустить агентный пайплайн на датасете и посмотреть метрики.\n"
        "- **История задач** — вернуться к прошлым запускам и отчётам.\n"
        "- **Рассуждения агентов** — изучить шаги, решения и оценки Critic.\n"
        "- **HITL** — подтвердить решения модели и разметить неопределённые примеры.\n"
        "- **Ablation-оценка** — сравнить 8 конфигураций на разных долях данных."
    )

    with st.expander("Доступные датасеты", expanded=True):
        try:
            payload = common.api_get("/datasets")
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            if payload["items"]:
                frame = pd.DataFrame(payload["items"])
                frame["size, КБ"] = (frame["size_bytes"] / 1024).round(1)
                st.dataframe(
                    frame[["source", "name", "path", "size, КБ"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("В каталоге data/ пока нет датасетов.")

    with st.expander("Режимы ablation-оценки"):
        try:
            modes = common.api_get("/eval/modes")["modes"]
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.dataframe(pd.DataFrame(modes), use_container_width=True, hide_index=True)

    if common.current_user():
        try:
            stats = common.api_get("/admin/stats")
        except Exception:  # noqa: BLE001 — у пользователя может не быть прав
            return
        st.subheader("Статистика системы")
        left, middle, right = st.columns(3)
        left.metric("Пользователей", stats.get("users", 0))
        middle.metric("Задач прогноза", stats.get("tasks", 0))
        right.metric("Кэш", (stats.get("cache") or {}).get("entries", 0))
        statuses = stats.get("task_statuses") or {}
        if statuses:
            st.bar_chart(pd.DataFrame({"Задачи": statuses}))
