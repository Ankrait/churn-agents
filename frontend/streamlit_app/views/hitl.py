"""HITL: подтверждение решений агентов и активное обучение."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common

ACTIONS = {
    "accept": "Принять решение агентов",
    "change_model": "Сменить модель",
    "change_threshold": "Изменить порог",
    "retry": "Повторить подбор",
}
MODELS = (
    "fit_logistic_regression",
    "fit_random_forest",
    "fit_tabular_xgboost",
    "fit_gradient_boosting",
)


def render() -> None:
    st.title("🧑‍⚖️ HITL и активное обучение")
    st.caption("Человек подтверждает спорные решения и размечает неопределённые примеры.")

    pending_tab, learning_tab, feedback_tab = st.tabs(
        ["Ожидают решения", "Активное обучение", "История отзывов"]
    )
    with pending_tab:
        _render_pending()
    with learning_tab:
        _render_active_learning()
    with feedback_tab:
        _render_feedback()


def _render_pending() -> None:
    try:
        payload = common.api_get("/hitl/pending")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    items = payload.get("items") or []
    if not items:
        st.success("Нет запросов, ожидающих решения.")
        return
    st.write(f"Всего запросов: **{payload.get('count', len(items))}**")
    for item in items:
        with st.expander(f"{item['task_id']} · {item['reason']}"):
            st.caption(f"Создан: {item['created_at']}")
            st.json(item.get("options") or {})
            with st.form(f"resolve_{item['id']}"):
                action = st.selectbox(
                    "Действие",
                    list(ACTIONS),
                    format_func=lambda value: ACTIONS[value],
                )
                model_type = st.selectbox("Модель (для смены)", ["—", *MODELS])
                threshold = st.slider("Порог (для смены)", 0.05, 0.95, 0.5, 0.05)
                comment = st.text_input("Комментарий")
                submitted = st.form_submit_button("Отправить решение")
            if submitted:
                resolution = {"action": action, "comment": comment}
                if action == "change_model" and model_type != "—":
                    resolution["model_type"] = model_type
                if action == "change_threshold":
                    resolution["threshold"] = threshold
                try:
                    result = common.api_post(
                        f"/hitl/{item['task_id']}/resolve",
                        json=resolution,
                        timeout=900,
                    )
                except Exception as exc:  # noqa: BLE001
                    common.show_error(exc)
                else:
                    st.success(f"Задача обновлена: статус {result['status']}")
                    metrics = (result.get("state") or {}).get("metrics") or {}
                    if metrics:
                        st.json(metrics)
                    st.rerun()


def _render_active_learning() -> None:
    status = st.radio("Статус элементов", ["pending", "confirmed", "rejected"], horizontal=True)
    try:
        payload = common.api_get("/hitl/active-learning", params={"status": status})
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return

    stats = payload.get("stats") or {}
    if stats:
        columns = st.columns(len(stats))
        for column, (key, value) in zip(columns, stats.items()):
            column.metric(key, value if not isinstance(value, float) else f"{value:.2f}")

    items = payload.get("items") or []
    if not items:
        st.info("Элементов с выбранным статусом нет.")
        return

    labels = {
        f"{item['id']} · p={item.get('probability')} · u={item.get('uncertainty')}": item
        for item in items
    }
    selected_label = st.selectbox("Пример", list(labels))
    item = labels[selected_label]
    st.caption(
        f"Задача `{item['task_id']}` · предсказание `{item.get('predicted_label')}` · "
        f"неопределённость `{item.get('uncertainty')}`"
    )
    with st.expander("Признаки объекта", expanded=True):
        st.json(item.get("features") or {})

    with st.form(f"review_{item['id']}"):
        label = st.text_input("Исправленная метка", value=str(item.get("predicted_label") or ""))
        comment = st.text_input("Комментарий")
        add_to_kb = st.checkbox("Добавить подтверждённый пример в базу знаний", value=True)
        confirm_col, reject_col = st.columns(2)
        confirmed = confirm_col.form_submit_button("✅ Подтвердить", use_container_width=True)
        rejected = reject_col.form_submit_button("❌ Отклонить", use_container_width=True)

    if confirmed:
        try:
            result = common.api_post(
                f"/hitl/active-learning/{item['id']}/confirm",
                json={"corrected_label": label, "comment": comment, "add_to_kb": add_to_kb},
            )
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.success(f"Элемент подтверждён: {result.get('status')}")
            st.rerun()
    if rejected:
        try:
            common.api_post(
                f"/hitl/active-learning/{item['id']}/reject",
                json={"comment": comment},
            )
        except Exception as exc:  # noqa: BLE001
            common.show_error(exc)
        else:
            st.success("Элемент отклонён.")
            st.rerun()


def _render_feedback() -> None:
    try:
        payload = common.api_get("/hitl/feedback")
    except Exception as exc:  # noqa: BLE001
        common.show_error(exc)
        return
    items = payload.get("items") or []
    if not items:
        st.info("Отзывов пока нет.")
        return
    st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
