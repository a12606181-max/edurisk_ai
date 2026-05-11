from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_generator import generate_synthetic_students
from src.platform_repository import get_alerts, list_teachers, load_students_dataframe, replace_metrics_for_existing_students, sync_ai_pipeline
from src.ui_presenters import render_alert_cards
from src.visualizations import plot_group_average_risk, plot_risk_distribution


def render_admin_dashboard(bundle: dict) -> None:
    df = load_students_dataframe()
    teachers_df = list_teachers()
    alerts_df = get_alerts()

    st.markdown("## Кабинет администратора")
    st.caption("Общий обзор платформы без лишних разделов и перегруженной аналитики.")

    if df.empty:
        st.warning("В системе пока нет студентов.")
        return

    critical_count = int((df["ai_risk_group"] == "Критический риск").sum())
    high_count = int((df["ai_risk_group"] == "Высокий риск").sum())
    teacher_count = int(len(teachers_df))
    avg_attendance = float(df["attendance_rate"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Студентов", len(df))
    k2.metric("Преподавателей", teacher_count)
    k3.metric("Высокий и критический риск", high_count + critical_count)
    k4.metric("Средняя посещаемость", f"{avg_attendance:.1f}%")

    chart_left, chart_right = st.columns(2)
    chart_left.plotly_chart(plot_risk_distribution(df), width="stretch")
    chart_right.plotly_chart(plot_group_average_risk(df), width="stretch")

    expander = st.expander("Сервисные действия администратора")
    with expander:
        uploaded_file = st.file_uploader("Загрузить файл с новыми метриками студентов", type=["csv"], key="admin_csv")
        if uploaded_file is not None:
            uploaded_df = pd.read_csv(uploaded_file)
            st.dataframe(uploaded_df.head(8), width="stretch", hide_index=True)
            if st.button("Применить файл и пересчитать диагностику", width="stretch"):
                st.session_state["model_bundle"] = replace_metrics_for_existing_students(uploaded_df, random_state=42)
                st.success("Метрики обновлены.")
                st.rerun()

        generator_col1, generator_col2 = st.columns(2)
        sample_size = generator_col1.slider("Количество студентов в учебном наборе", min_value=80, max_value=500, value=max(len(df), 80), step=10)
        random_state = generator_col2.number_input("Параметр генерации", min_value=1, max_value=9999, value=42, step=1)
        if st.button("Сформировать новый учебный набор и переобучить модель", width="stretch"):
            generated_df = generate_synthetic_students(sample_size, random_state=int(random_state))
            st.session_state["model_bundle"] = replace_metrics_for_existing_students(generated_df, random_state=int(random_state))
            st.success("Новый набор данных подготовлен.")
            st.rerun()

        if st.button("Переобучить модель на текущих данных", width="stretch"):
            st.session_state["model_bundle"] = sync_ai_pipeline(random_state=42)
            st.success("Модель переобучена.")
            st.rerun()

    teachers_col, alerts_col = st.columns(2)
    with teachers_col:
        st.markdown("### Преподаватели и их группы")
        display_teachers = teachers_df.rename(
            columns={
                "teacher_id": "Идентификатор преподавателя",
                "full_name": "ФИО",
                "department": "Отделение",
                "subjects": "Предметы",
                "institution_name": "Учреждение",
                "managed_group": "Группа",
                "email": "Электронная почта",
            }
        )
        st.dataframe(display_teachers, width="stretch", hide_index=True)

    with alerts_col:
        st.markdown("### Критичные случаи")
        priority_df = df[
            [
                "student_id",
                "student_name",
                "institution_name",
                "group_name",
                "teacher_name",
                "ai_risk_score",
                "ai_risk_group",
                "contextual_risk_delta",
                "latest_test_name",
                "latest_test_severity",
                "intervention_priority",
            ]
        ].sort_values(["ai_risk_score", "student_name"], ascending=[False, True]).head(15)
        priority_df = priority_df.rename(
            columns={
                "student_id": "Идентификатор студента",
                "student_name": "ФИО",
                "institution_name": "Учреждение",
                "group_name": "Группа",
                "teacher_name": "Преподаватель",
                "ai_risk_score": "Общий риск",
                "ai_risk_group": "Уровень риска",
                "contextual_risk_delta": "Изменение от новых отметок",
                "latest_test_name": "Последний тест",
                "latest_test_severity": "Сигнал по тесту",
                "intervention_priority": "Приоритет",
            }
        )
        st.dataframe(priority_df, width="stretch", hide_index=True)

    st.markdown("### Последние оповещения")
    render_alert_cards(alerts_df.head(12), empty_text="Сейчас новых сигналов нет.")
