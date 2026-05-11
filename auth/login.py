from __future__ import annotations

import streamlit as st

from src.platform_repository import authenticate_user


def render_login_page() -> None:
    st.markdown("### Вход в платформу")
    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Электронная почта")
        password = st.text_input("Пароль", type="password")
        submitted = st.form_submit_button("Войти", width="stretch")

        if submitted:
            user = authenticate_user(email, password)
            if user is None:
                st.error("Неверная электронная почта или пароль.")
            else:
                st.session_state["auth_user"] = user
                st.session_state["current_page"] = None
                st.success(f"Здравствуйте, {user['full_name']}.")
                st.rerun()


def logout() -> None:
    for key in ["auth_user", "current_page"]:
        if key in st.session_state:
            del st.session_state[key]
