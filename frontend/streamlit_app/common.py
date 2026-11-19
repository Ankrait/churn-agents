"""Общий HTTP-клиент и элементы интерфейса Streamlit."""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("MFL_API_URL", "http://localhost:8000")


class ApiError(RuntimeError):
    """Ошибка вызова backend API."""

    def __init__(self, status_code: int, detail: Any) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


def api_base() -> str:
    return str(st.session_state.get("api_base") or DEFAULT_API_URL).rstrip("/")


def token() -> Optional[str]:
    return st.session_state.get("access_token")


def current_user() -> Optional[dict[str, Any]]:
    return st.session_state.get("current_user")


def auth_headers() -> dict[str, str]:
    value = token()
    return {"Authorization": f"Bearer {value}"} if value else {}


def request(
    method: str,
    path: str,
    *,
    timeout: float = 120.0,
    **kwargs: Any,
) -> Any:
    url = f"{api_base()}{path}"
    headers = {**auth_headers(), **(kwargs.pop("headers", None) or {})}
    try:
        response = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(0, f"Backend недоступен по адресу {api_base()}: {exc}") from exc
    if response.status_code >= 400:
        try:
            payload = response.json()
        except ValueError:
            payload = response.text
        detail = payload.get("detail") or payload.get("message") if isinstance(payload, dict) else payload
        raise ApiError(response.status_code, detail or payload)
    if not response.content:
        return None
    return response.json()


def api_get(path: str, *, timeout: float = 60.0, **kwargs: Any) -> Any:
    return request("GET", path, timeout=timeout, **kwargs)


def api_post(path: str, *, timeout: float = 120.0, **kwargs: Any) -> Any:
    return request("POST", path, timeout=timeout, **kwargs)


def api_delete(path: str, *, timeout: float = 60.0, **kwargs: Any) -> Any:
    return request("DELETE", path, timeout=timeout, **kwargs)


def login(email: str, password: str) -> dict[str, Any]:
    payload = api_post("/auth/login", json={"email": email, "password": password})
    st.session_state["access_token"] = payload["access_token"]
    profile = api_get("/auth/me")
    st.session_state["current_user"] = profile
    return profile


def logout() -> None:
    for key in ("access_token", "current_user"):
        st.session_state.pop(key, None)


def show_error(exc: Exception) -> None:
    if isinstance(exc, ApiError):
        st.error(f"Ошибка API ({exc.status_code}): {exc.detail}")
    else:
        st.error(f"Ошибка: {exc}")


def health_snapshot() -> Optional[dict[str, Any]]:
    try:
        return api_get("/health", timeout=15)
    except Exception:  # noqa: BLE001 — индикатор не должен ломать страницу
        return None


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Подключение")
        st.text_input(
            "Адрес API",
            value=st.session_state.get("api_base", DEFAULT_API_URL),
            key="api_base_input",
            on_change=_apply_api_base,
        )
        health = health_snapshot()
        if health:
            st.success(f"API доступен · {health.get('status', 'ok')}")
        else:
            st.error("API недоступен")

        st.divider()
        user = current_user()
        if user:
            st.write(f"**{user.get('username') or user.get('email')}**")
            st.caption(f"Роль: {user.get('role')}")
            if st.button("Выйти", use_container_width=True):
                logout()
                st.rerun()
        else:
            st.caption("Анонимный режим доступен; вход нужен для HITL и админки.")
            with st.form("login_form"):
                email = st.text_input("E-mail", value="admin@example.com")
                password = st.text_input("Пароль", type="password")
                submitted = st.form_submit_button("Войти", use_container_width=True)
            if submitted:
                try:
                    profile = login(email, password)
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)
                else:
                    st.success(f"Вход выполнен: {profile.get('role')}")
                    st.rerun()
        st.divider()
        st.caption("MLF-2026 · прогноз оттока клиентов")


def _apply_api_base() -> None:
    st.session_state["api_base"] = st.session_state["api_base_input"].rstrip("/")


def download_json(label: str, payload: Any, filename: str) -> None:
    import json

    st.download_button(
        label,
        data=json.dumps(payload, ensure_ascii=False, indent=2),
        file_name=filename,
        mime="application/json",
    )


def poll_job(job_id: str, *, interval: float = 2.0, max_wait: float = 900.0) -> dict[str, Any]:
    """Ожидает завершения фонового eval-задания."""
    deadline = time.time() + max_wait
    placeholder = st.empty()
    while time.time() < deadline:
        job = api_get(f"/eval/jobs/{job_id}")
        placeholder.info(
            f"Статус: {job.get('status')} · шагов: {len(job.get('progress') or [])}"
        )
        if job.get("status") in {"completed", "failed", "error"}:
            placeholder.empty()
            return job
        time.sleep(interval)
    placeholder.warning("Превышено время ожидания задания")
    return api_get(f"/eval/jobs/{job_id}")
