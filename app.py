from __future__ import annotations

import streamlit as st

from auth.login import logout, render_login_page
from auth.register import render_registration_page
from auth.roles import (
    ADMIN,
    AI_ANALYTICS,
    MY_ANALYTICS,
    MY_DASHBOARD,
    MY_GROUP,
    RECOMMENDATION_CENTER,
    STUDENT,
    STUDENT_PROFILE,
    SYSTEM_OVERVIEW,
    TEACHER,
    TRAINING_SIMULATOR,
    USER_MANAGEMENT,
    get_pages_for_role,
)
from pages.admin_dashboard import render_admin_dashboard
from pages.analytics import render_ai_analytics, render_student_profile_page
from pages.recommendations import render_recommendations_center
from pages.student_dashboard import render_student_dashboard
from pages.teacher_dashboard import render_teacher_dashboard
from pages.training_simulator import render_training_simulator
from pages.user_management import render_user_management
from src.platform_repository import get_model_bundle, get_user_context, initialize_platform

st.set_page_config(
    page_title="Учебный пульс",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles(dark_mode: bool) -> None:
    if dark_mode:
        background = "linear-gradient(180deg, #3f0856 0%, #39074f 52%, #320547 100%)"
        surface = "rgba(69, 18, 92, 0.95)"
        surface_soft = "rgba(80, 24, 105, 0.97)"
        text = "#f8f1fb"
        muted = "#dbc9e6"
        accent = "#c9afdb"
        accent_soft = "#eee2f5"
        accent_rgb = "201, 175, 219"
        border = "rgba(246, 237, 252, 0.14)"
        secondary = "#4a1262"
        shadow = "0 22px 48px rgba(26, 7, 38, 0.20)"
        hero = "linear-gradient(135deg, #4d1367 0%, #430d5b 55%, #3a084f 100%)"
        brand_bg = "linear-gradient(180deg, rgba(77, 19, 103, 0.96), rgba(64, 14, 87, 0.96))"
        promo_bg = "linear-gradient(160deg, rgba(89, 29, 116, 0.98) 0%, rgba(74, 20, 98, 0.98) 100%)"
        promo_text = "#f8f1fb"
    else:
        background = "linear-gradient(180deg, #ece9ff 0%, #e5e0ff 48%, #ddd6ff 100%)"
        surface = "rgba(255, 255, 255, 0.96)"
        surface_soft = "rgba(247, 244, 255, 0.98)"
        text = "#261f42"
        muted = "#746d94"
        accent = "#7458f6"
        accent_soft = "#9e8dff"
        accent_rgb = "116, 88, 246"
        border = "rgba(116, 88, 246, 0.12)"
        secondary = "#f3efff"
        shadow = "0 18px 44px rgba(92, 76, 173, 0.14)"
        hero = "linear-gradient(135deg, #8f70ff 0%, #7458f6 55%, #6246ea 100%)"
        brand_bg = "linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(242, 238, 255, 0.98))"
        promo_bg = "linear-gradient(160deg, #ffffff 0%, #efeaff 100%)"
        promo_text = "#261f42"

    st.markdown(
        f"""
        <style>
            :root {{
                --app-bg: {background};
                --surface: {surface};
                --surface-soft: {surface_soft};
                --text: {text};
                --muted: {muted};
                --accent: {accent};
                --accent-soft: {accent_soft};
                --accent-rgb: {accent_rgb};
                --border: {border};
                --secondary: {secondary};
                --shadow: {shadow};
                --hero: {hero};
                --brand-bg: {brand_bg};
                --promo-bg: {promo_bg};
                --promo-text: {promo_text};
            }}

            html, body, [class*="st-"], [data-testid="stAppViewContainer"], button, input, textarea, select, label, p, span, div {{
                font-family: "Segoe UI", "Trebuchet MS", sans-serif !important;
                font-kerning: normal;
                text-rendering: optimizeLegibility;
            }}

            .stApp {{
                background: var(--app-bg);
                color: var(--text) !important;
            }}

            [data-testid="stHeader"] {{
                background: transparent;
            }}

            [data-testid="stSidebar"],
            [data-testid="collapsedControl"],
            [data-testid="stToolbar"],
            [data-testid="stElementToolbar"] {{
                display: none !important;
            }}

            #MainMenu, footer {{
                visibility: hidden !important;
            }}

            [data-testid="stAppViewContainer"] > .main {{
                padding-top: 1.4rem;
            }}

            h1, h2, h3 {{
                color: var(--text) !important;
                letter-spacing: -0.015em;
                line-height: 1.18;
            }}

            p, label, span, div, li, small {{
                color: var(--text);
                line-height: 1.45;
            }}

            .top-card, .section-card, .sidebar-card, .toolbar-card, .promo-card {{
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 24px;
                padding: 1.15rem 1.25rem;
                box-shadow: var(--shadow);
                margin-bottom: 1rem;
            }}

            .hero {{
                background: var(--hero);
                color: white;
                border-radius: 30px;
                padding: 2.25rem 2.35rem;
                margin-bottom: 1.25rem;
                box-shadow: 0 26px 52px rgba(54, 28, 11, 0.28);
            }}

            .hero h1 {{
                margin: 0 0 0.6rem 0;
                font-size: 2.9rem;
                max-width: 16ch;
            }}

            .hero p {{
                margin: 0;
                font-size: 1.05rem;
                line-height: 1.6;
                max-width: 60ch;
            }}

            .muted {{
                color: var(--muted) !important;
            }}

            .brand-card {{
                background: var(--brand-bg);
                border: 1px solid var(--border);
                border-radius: 28px;
                padding: 1.4rem 1.3rem;
                margin-bottom: 1rem;
                box-shadow: var(--shadow);
            }}

            .brand-title {{
                font-size: 1.9rem;
                font-weight: 800;
                color: var(--accent-soft);
                letter-spacing: -0.02em;
                margin: 0;
                line-height: 1.12;
            }}

            .brand-note {{
                margin-top: 0.45rem;
                color: var(--muted);
                font-size: 0.95rem;
                line-height: 1.5;
            }}

            .toolbar-card {{
                background: var(--surface);
                min-height: 88px;
            }}

            .search-shell {{
                background: var(--surface-soft);
                border: 1px solid var(--border);
                border-radius: 18px;
                padding: 0.85rem 1rem;
                color: var(--muted);
                font-size: 0.98rem;
            }}

            .status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.45rem 0.8rem;
                border-radius: 999px;
                background: rgba(var(--accent-rgb), 0.12);
                border: 1px solid rgba(var(--accent-rgb), 0.18);
                color: var(--text);
                font-size: 0.92rem;
                margin-right: 0.5rem;
            }}

            .promo-card {{
                background: var(--promo-bg);
                color: var(--promo-text);
            }}

            .top-card, .section-card, .sidebar-card, .toolbar-card, .promo-card, .brand-card {{
                color: var(--text) !important;
            }}

            .promo-card h4 {{
                color: var(--promo-text);
                margin: 0 0 0.4rem 0;
                font-size: 1.25rem;
            }}

            .promo-card p {{
                margin: 0;
                line-height: 1.55;
                font-size: 0.98rem;
            }}

            .shell-title {{
                font-size: 1.6rem;
                font-weight: 800;
                margin: 0;
                color: var(--text);
            }}

            .stButton > button,
            .stDownloadButton > button,
            .stFormSubmitButton > button {{
                width: 100%;
                min-height: 52px;
                border-radius: 18px;
                font-size: 1rem;
                font-weight: 700;
                line-height: 1.2;
                border: 1px solid var(--border);
                background: linear-gradient(180deg, rgba(var(--accent-rgb), 0.18), rgba(var(--accent-rgb), 0.10));
                color: var(--text);
                box-shadow: none;
            }}

            .stButton > button:hover,
            .stDownloadButton > button:hover,
            .stFormSubmitButton > button:hover {{
                border-color: rgba(255,255,255,0.32);
                color: var(--text);
            }}

            .stTextInput input,
            .stNumberInput input,
            .stTextArea textarea {{
                font-size: 1rem !important;
                color: var(--text) !important;
                caret-color: var(--text) !important;
                -webkit-text-fill-color: var(--text) !important;
                background: var(--surface-soft) !important;
            }}

            div[data-baseweb="select"] > div,
            div[data-baseweb="input"] > div,
            .stTextInput > div > div,
            .stTextArea textarea {{
                min-height: 52px;
                border-radius: 16px;
                background: var(--surface-soft) !important;
                border-color: var(--border) !important;
                color: var(--text) !important;
            }}

            input:-webkit-autofill,
            input:-webkit-autofill:hover,
            input:-webkit-autofill:focus,
            textarea:-webkit-autofill,
            select:-webkit-autofill {{
                -webkit-text-fill-color: var(--text) !important;
                box-shadow: 0 0 0 1000px var(--surface-soft) inset !important;
                transition: background-color 9999s ease-in-out 0s !important;
                caret-color: var(--text) !important;
            }}

            input::placeholder, textarea::placeholder {{
                color: var(--text) !important;
                opacity: 0.7 !important;
            }}

            input::-webkit-input-placeholder, textarea::-webkit-input-placeholder {{
                color: var(--text) !important;
                opacity: 1 !important;
            }}

            .stRadio label, .stSelectbox label, .stTextInput label, .stTextArea label {{
                font-size: 0.98rem !important;
                color: var(--text) !important;
            }}

            .stMarkdown, .stCaption, .stRadio, .stSelectbox, .stTextInput, .stTextArea, .stNumberInput {{
                color: var(--text) !important;
            }}

            [data-baseweb="tag"] {{
                font-size: 1rem !important;
            }}

            div[data-testid="stMetric"] {{
                background: var(--surface-soft);
                border: 1px solid var(--border);
                border-radius: 22px;
                padding: 1rem;
                box-shadow: none;
            }}

            div[data-testid="stMetricLabel"] {{
                font-size: 0.95rem;
                color: var(--muted);
            }}

            div[data-testid="stMetricValue"] {{
                font-size: 1.9rem;
                color: var(--text) !important;
            }}

            table, .stDataFrame {{
                font-size: 1rem;
            }}

            .stDataFrame, div[data-testid="stDataFrame"] {{
                border-radius: 22px !important;
                overflow: hidden !important;
                border: 1px solid var(--border);
                background: var(--surface);
            }}

            div[data-testid="stDataFrame"] [role="gridcell"],
            div[data-testid="stDataFrame"] [role="columnheader"] {{
                line-height: 1.35 !important;
            }}

            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.5rem;
                background: transparent;
                flex-wrap: wrap;
            }}

            .stTabs [data-baseweb="tab"] {{
                background: var(--surface-soft);
                border: 1px solid var(--border);
                border-radius: 16px;
                color: var(--muted) !important;
                padding: 0.55rem 1rem;
                min-height: 56px;
            }}

            .stTabs [data-baseweb="tab"] p {{
                white-space: normal !important;
                line-height: 1.3 !important;
                text-align: center;
            }}

            .stTabs [aria-selected="true"] {{
                background: rgba(var(--accent-rgb), 0.14) !important;
                color: var(--text) !important;
            }}

            .stRadio [role="radiogroup"] label, .stRadio [role="radiogroup"] p {{
                color: var(--text) !important;
            }}

            .stSelectbox div[data-baseweb="select"] * {{
                color: var(--text) !important;
            }}

            .stExpander {{
                border-radius: 22px !important;
                border: 1px solid var(--border) !important;
                background: var(--surface) !important;
            }}

            .stAlert {{
                border-radius: 20px !important;
                border: 1px solid var(--border) !important;
                background: var(--surface-soft) !important;
            }}

            .js-plotly-plot .plotly .gtitle,
            .js-plotly-plot .plotly .xtick text,
            .js-plotly-plot .plotly .ytick text,
            .js-plotly-plot .plotly .legendtext,
            .js-plotly-plot .plotly .slicetext,
            .js-plotly-plot .plotly .annotation-text,
            .js-plotly-plot .plotly .colorbar text {{
                fill: var(--text) !important;
            }}

            .js-plotly-plot .plotly .g-gtitle text,
            .js-plotly-plot .plotly .infolayer text,
            .js-plotly-plot .plotly .indicator text {{
                fill: var(--text) !important;
            }}

            @media (max-width: 900px) {{
                .hero h1 {{
                    font-size: 2.2rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def bootstrap_platform() -> None:
    if not st.session_state.get("platform_bootstrapped"):
        st.session_state["model_bundle"] = initialize_platform(seed_students=120, random_state=42)
        st.session_state["platform_bootstrapped"] = True
    elif "model_bundle" not in st.session_state:
        st.session_state["model_bundle"] = get_model_bundle()


def refresh_authenticated_user() -> None:
    auth_user = st.session_state.get("auth_user")
    if not auth_user:
        return
    try:
        st.session_state["auth_user"] = get_user_context(int(auth_user["id"]))
    except Exception:
        logout()
        st.rerun()


def render_public_landing() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Учебный пульс колледжа</h1>
            <p>
                Онлайн-платформа и учебный тренажёр для раннего выявления учебных трудностей, выгорания и потери вовлечённости.
                Куратор работает со своей группой, студент видит только свой кабинет, а аналитика и кейсовый модуль объединяют цифровые метрики,
                наблюдения преподавателя и самочувствие.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        login_tab, register_tab = st.tabs(["Вход", "Регистрация"])
        with login_tab:
            render_login_page()
        with register_tab:
            render_registration_page()

    with right:
        st.markdown(
            """
            <div class="section-card">
                <h3>Демо-доступ</h3>
                <p><strong>Администратор:</strong> admin@edurisk.ai / Admin123!</p>
                <p><strong>Преподаватели:</strong> teacher1@edurisk.ai ... teacher5@edurisk.ai / Teacher123!</p>
                <p><strong>Студенты:</strong> student001@edurisk.ai ... / Student123!</p>
                <p class="muted">Пароли остаются в исходном виде только для входа, в базе они хранятся в защищённом виде.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="section-card">
                <h3>Что уже умеет платформа</h3>
                <p>Студент может привязаться к преподавателю автоматически по учреждению и группе.</p>
                <p>Преподаватель может сам добавлять студентов в свою группу.</p>
                <p>Диагностика учитывает не только модель, но и наблюдения преподавателя и еженедельное самочувствие студента.</p>
                <p>Отдельный учебный тренажёр превращает аналитику в практические кейсы с заданиями, проверкой решений и итоговой оценкой.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_top_navigation(user: dict):
    pages = get_pages_for_role(user["role"])
    default_page = st.session_state.get("current_page", pages[0])

    left, right = st.columns([0.24, 0.76], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="brand-card">
                <div class="brand-title">Учебный пульс</div>
                <div class="brand-note">Цифровая платформа для сопровождения студентов, групп и преподавателей.</div>
            </div>
            <div class="sidebar-card">
                <h3 style="margin-bottom:0.35rem;">{user['full_name']}</h3>
                <div class="muted">Роль: {role_caption(user['role'])}</div>
                <div class="muted">{extra_caption(user)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        selected_page = st.radio(
            "Разделы",
            pages,
            index=pages.index(default_page) if default_page in pages else 0,
            horizontal=False,
            label_visibility="collapsed",
        )
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="promo-card">
                <h4>Фокус недели</h4>
                <p>Следите за динамикой риска, учебной активностью и заметками преподавателей в одном рабочем пространстве.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        top_left, top_mid, top_right = st.columns([0.52, 0.26, 0.22], gap="medium")
        with top_left:
            st.markdown(
                f"""
                <div class="toolbar-card">
                    <div class="search-shell">Раздел: <strong>{selected_page}</strong><br><span class="muted">Рабочее пространство платформы для мониторинга и сопровождения студентов</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_mid:
            st.markdown(
                f"""
                <div class="toolbar-card">
                    <div class="status-pill">● {role_caption(user['role'])}</div>
                    <div class="status-pill">● {user.get('institution_name', 'Платформа')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_right:
            theme_mode = st.radio(
                "Оформление",
                ["Тёмная", "Светлая"],
                index=0 if st.session_state.get("theme_mode", "Тёмная") == "Тёмная" else 1,
                key="theme_mode",
                horizontal=True,
                label_visibility="collapsed",
            )
            if st.button("Выйти из профиля", width="stretch"):
                logout()
                st.rerun()
            st.markdown(
                f"""
                <div class="sidebar-card" style="padding:0.85rem 1rem;">
                    <div class="muted">Интерфейс</div>
                    <div class="shell-title">{theme_mode} тема</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.session_state["current_page"] = selected_page
    return selected_page, right


def role_caption(role: str) -> str:
    return {
        ADMIN: "Администратор",
        TEACHER: "Преподаватель",
        STUDENT: "Студент",
    }.get(role, role)


def extra_caption(user: dict) -> str:
    if user["role"] == TEACHER:
        return f"{user.get('institution_name', '')} • группа {user.get('managed_group', '-')}"
    if user["role"] == STUDENT:
        return f"{user.get('institution_name', '')} • группа {user.get('group_name', '-')}"
    return "Полный доступ к платформе"


def route_page(user: dict, page: str) -> None:
    bundle = st.session_state["model_bundle"]

    if user["role"] == ADMIN:
        if page == SYSTEM_OVERVIEW:
            render_admin_dashboard(bundle)
        elif page == AI_ANALYTICS:
            render_ai_analytics(user, bundle)
        elif page == STUDENT_PROFILE:
            render_student_profile_page(user, bundle)
        elif page == TRAINING_SIMULATOR:
            render_training_simulator(user, bundle)
        elif page == RECOMMENDATION_CENTER:
            render_recommendations_center(user)
        elif page == USER_MANAGEMENT:
            render_user_management(user)
        return

    if user["role"] == TEACHER:
        if page == MY_GROUP:
            render_teacher_dashboard(user)
        elif page == AI_ANALYTICS:
            render_ai_analytics(user, bundle)
        elif page == STUDENT_PROFILE:
            render_student_profile_page(user, bundle)
        elif page == TRAINING_SIMULATOR:
            render_training_simulator(user, bundle)
        elif page == RECOMMENDATION_CENTER:
            render_recommendations_center(user)
        return

    if user["role"] == STUDENT:
        if page == MY_DASHBOARD:
            render_student_dashboard(user)
        elif page == MY_ANALYTICS:
            render_ai_analytics(user, bundle)
        elif page == TRAINING_SIMULATOR:
            render_training_simulator(user, bundle)


def main() -> None:
    bootstrap_platform()
    refresh_authenticated_user()

    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Тёмная"
    dark_mode = st.session_state.get("theme_mode", "Тёмная") == "Тёмная"
    st.session_state["dark_mode"] = dark_mode
    inject_styles(dark_mode)

    user = st.session_state.get("auth_user")
    if user is None:
        render_public_landing()
        return

    page, content_col = render_top_navigation(user)
    with content_col:
        route_page(user, page)


if __name__ == "__main__":
    main()
