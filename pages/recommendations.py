from __future__ import annotations

import streamlit as st

from src.platform_repository import get_alerts, get_student_recommendations, load_students_dataframe
from src.ui_presenters import render_alert_cards, render_recommendation_cards


def render_recommendations_center(user: dict) -> None:
    scope_df = load_students_dataframe(user=None if user["role"] == "Admin" else user)
    alerts_df = get_alerts(user=None if user["role"] == "Admin" else user)

    st.markdown("## Центр рекомендаций")

    if scope_df.empty:
        st.info("Рекомендации пока недоступны.")
        return

    if user["role"] == "Student":
        student_id = user["student_id"]
    else:
        labels = scope_df[["student_id", "student_name"]].drop_duplicates()
        selected_label = st.selectbox(
            "Выберите студента",
            labels.apply(lambda row: f"{row['student_id']} • {row['student_name']}", axis=1).tolist(),
        )
        student_id = selected_label.split(" • ")[0]

    recommendations_df = get_student_recommendations(student_id)
    st.markdown("### Персональные рекомендации")
    render_recommendation_cards(recommendations_df)

    if user["role"] in {"Admin", "Teacher"}:
        st.markdown("### Лента сигналов")
        render_alert_cards(alerts_df, empty_text="Новых сигналов пока нет.")
