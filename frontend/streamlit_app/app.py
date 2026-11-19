"""Streamlit-интерфейс MLF Churn Agents."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
from views import admin, evaluation, forecast, hitl, home, knowledge, reasoning, tasks  # noqa: E402

st.set_page_config(
    page_title="MLF Churn Agents",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(home.render, title="Главная", icon="🏠", url_path="home", default=True),
    st.Page(forecast.render, title="Прогноз оттока", icon="📈", url_path="forecast"),
    st.Page(tasks.render, title="История задач", icon="🗂️", url_path="tasks"),
    st.Page(reasoning.render, title="Рассуждения агентов", icon="🧠", url_path="reasoning"),
    st.Page(hitl.render, title="HITL и активное обучение", icon="🧑‍⚖️", url_path="hitl"),
    st.Page(evaluation.render, title="Ablation-оценка", icon="🔬", url_path="evaluation"),
    st.Page(knowledge.render, title="База знаний", icon="📚", url_path="knowledge"),
    st.Page(admin.render, title="Админ-панель", icon="⚙️", url_path="admin"),
]

navigation = st.navigation(
    {
        "Обзор": [pages[0]],
        "Моделирование": [pages[1], pages[2], pages[3]],
        "Контроль качества": [pages[4], pages[5]],
        "Знания": [pages[6]],
        "Система": [pages[7]],
    }
)

common.render_sidebar()
navigation.run()
