"""Администрирование и здоровье системы."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common


def render() -> None:
    st.title("⚙️ Админ-панель")
    user = common.current_user()
    if not user:
        st.info("Раздел доступен после входа с ролью editor или admin.")
        return
    st.caption(f"Пользователь: **{user.get('username') or user.get('email')}** · роль `{user.get('role')}`")

    try:
        stats = common.api_get("/admin/stats")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    columns = st.columns(4)
    columns[0].metric("Пользователи", stats.get("users", 0))
    columns[1].metric("Задачи", stats.get("tasks", 0))
    columns[2].metric("Кейсы KB", stats.get("knowledge_base", 0))
    columns[3].metric("Термины", stats.get("glossary", 0))

    left, right = st.columns(2)
    with left:
        st.subheader("Статусы задач")
        statuses = stats.get("task_statuses") or {}
        if statuses:
            st.bar_chart(pd.DataFrame({"Задачи": statuses}))
        else:
            st.caption("Задач пока нет.")
    with right:
        st.subheader("Активное обучение")
        learning = stats.get("active_learning") or {}
        if learning:
            st.bar_chart(pd.DataFrame({"Элементы": learning}))
        else:
            st.caption("Элементов активного обучения нет.")

    st.subheader("Кэш")
    cache = stats.get("cache") or {}
    st.json(cache)
    if user.get("role") == "admin" and st.button("Очистить кэш"):
        try:
            result = common.api_delete("/admin/cache")
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.success(f"Удалено записей: {result.get('removed', 0)}")
            st.rerun()

    st.subheader("RAG и LLM")
    retrieval = stats.get("retrieval") or {}
    st.json(retrieval)
    try:
        llm = common.api_get("/admin/llm/health")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
    else:
        st.json(llm)

    st.subheader("Конфигурация")
    st.markdown(
        f"- Провайдер LLM: `{stats.get('llm_provider')}` (fallback `{stats.get('llm_fallback')}`)\n"
        f"- Векторный бэкенд: `{stats.get('vector_backend')}`\n"
        f"- Окружение: `{stats.get('env')}` · версия `{stats.get('version')}`\n"
        f"- Обязательная авторизация: `{stats.get('auth_required')}`"
    )
    modes = stats.get("eval_modes") or []
    if modes:
        st.caption("Режимы оценки: " + ", ".join(f"`{mode}`" for mode in modes))

    if st.button("🔄 Пересобрать индекс RAG"):
        try:
            result = common.api_post("/admin/kb/reindex")
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.success(result.get("message", "Индекс сброшен."))
