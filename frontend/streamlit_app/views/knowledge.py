"""База знаний и глоссарий."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common


def render() -> None:
    st.title("📚 База знаний и глоссарий")
    st.caption("RAG использует эти материалы при выборе модели и построении рассуждений.")

    if not common.current_user():
        st.info("Раздел доступен после входа с ролью editor или admin.")
        return

    kb_tab, glossary_tab = st.tabs(["База знаний", "Глоссарий"])
    with kb_tab:
        _render_kb()
    with glossary_tab:
        _render_glossary()


def _render_kb() -> None:
    limit = st.slider("Сколько кейсов показать", 10, 200, 25, 5)
    try:
        payload = common.api_get("/admin/kb", params={"limit": limit})
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    st.metric("Всего кейсов", payload.get("total", 0))
    retrieval = payload.get("retrieval") or {}
    if retrieval:
        columns = st.columns(min(4, len(retrieval)))
        for index, (key, value) in enumerate(retrieval.items()):
            columns[index % len(columns)].metric(key, value)

    items = payload.get("items") or []
    if items:
        frame = pd.DataFrame(
            [
                {
                    "case_id": item["case_id"],
                    "тип": item["task_type"],
                    "задача": item["problem_type"],
                    "модель": item["best_model"],
                    "F1": (item.get("metrics") or {}).get("f1"),
                    "описание": item["description"],
                }
                for item in items
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
        chosen = st.selectbox("Детали кейса", frame["case_id"].tolist())
        selected = next(item for item in items if item["case_id"] == chosen)
        st.json(selected)

    left, right = st.columns([1, 1])
    if left.button("🔄 Пересобрать индекс RAG"):
        try:
            result = common.api_post("/admin/kb/reindex")
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.success(result.get("message", "Индекс будет пересобран."))
    if right.button("♻️ Очистить кэш прогнозов"):
        try:
            result = common.api_delete("/admin/cache")
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.success(f"Удалено записей: {result.get('removed', 0)}")


def _render_glossary() -> None:
    with st.form("glossary_search"):
        query = st.text_input("Поиск по термину или определению", value="")
        limit = st.slider("Сколько терминов показать", 10, 500, 50, 10)
        submitted = st.form_submit_button("Найти")
    if submitted:
        st.session_state["glossary_query"] = query
        st.session_state["glossary_limit"] = limit

    query = st.session_state.get("glossary_query", "")
    limit = st.session_state.get("glossary_limit", 50)
    try:
        payload = common.api_get(
            "/admin/glossary", params={"query": query, "limit": limit}
        )
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    st.metric("Всего терминов", payload.get("total", 0))
    items = payload.get("items") or []
    if items:
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)

    with st.expander("Добавить термин"):
        with st.form("glossary_add"):
            term = st.text_input("Термин")
            definition = st.text_area("Определение")
            category = st.text_input("Категория", value="ML")
            added = st.form_submit_button("Сохранить")
        if added:
            if not term.strip() or not definition.strip():
                st.error("Заполните термин и определение.")
            else:
                try:
                    result = common.api_post(
                        "/admin/glossary",
                        json=[
                            {
                                "term": term.strip(),
                                "definition": definition.strip(),
                                "category": category.strip() or "ML",
                            }
                        ],
                    )
                except Exception as exc:  # noqa: BLE001
                    common.show_error(exc)
                else:
                    st.success(
                        f"Термин добавлен. Всего в глоссарии: {result.get('total')}"
                    )
                    st.rerun()
