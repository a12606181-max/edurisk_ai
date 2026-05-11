from __future__ import annotations

import streamlit as st

from src.platform_repository import (
    create_student_account_for_teacher,
    get_alerts,
    get_student_recommendations,
    list_messages_for_user,
    list_teacher_feedback,
    load_students_dataframe,
    record_teacher_feedback,
    send_teacher_message,
    update_student_academic_metrics,
)
from src.ui_presenters import render_alert_cards, render_message_cards, render_recommendation_cards, render_student_group_table


def render_teacher_dashboard(user: dict) -> None:
    df = load_students_dataframe(user=user)
    alerts_df = get_alerts(user=user)
    sent_messages_df = list_messages_for_user(user)
    feedback_df = list_teacher_feedback(user["teacher_id"])

    st.markdown("## Кабинет преподавателя")
    st.caption(
        f"{user['institution_name']} • группа {user['managed_group']} • "
        f"{user.get('department', 'Без отделения')} • {user.get('subjects', 'Предметы не указаны')}"
    )

    student_count = int(len(df))
    high_risk_count = int(df["ai_risk_group"].isin(["Высокий риск", "Критический риск"]).sum()) if not df.empty else 0
    avg_attendance = float(df["attendance_rate"].mean()) if not df.empty else 0.0
    avg_burnout = float(df["burnout_probability"].mean() * 100) if not df.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Студентов в группе", student_count)
    k2.metric("Высокий риск", high_risk_count)
    k3.metric("Средняя посещаемость", f"{avg_attendance:.1f}%")
    k4.metric("Средний риск выгорания", f"{avg_burnout:.1f}%")

    tabs = st.tabs(["Моя группа", "Учебные показатели", "Добавить студента", "Сообщения", "Диагностика"])

    with tabs[0]:
        if df.empty:
            st.info("У вас пока нет прикреплённых студентов. Их можно добавить на вкладке регистрации.")
        else:
            filters_col1, filters_col2 = st.columns(2)
            risk_filter = filters_col1.multiselect(
                "Уровни риска",
                ["Низкий риск", "Умеренный риск", "Высокий риск", "Критический риск"],
                default=["Низкий риск", "Умеренный риск", "Высокий риск", "Критический риск"],
            )
            search_query = filters_col2.text_input("Поиск по ФИО или идентификатору студента")

            filtered_df = df[df["ai_risk_group"].isin(risk_filter)].copy()
            if search_query:
                filtered_df = filtered_df[
                    filtered_df["student_name"].str.contains(search_query, case=False, na=False)
                    | filtered_df["student_id"].str.contains(search_query, case=False, na=False)
                ]

            render_student_group_table(
                filtered_df.sort_values(["ai_risk_score", "student_name"], ascending=[False, True])
            )

            if filtered_df.empty:
                st.warning("По текущему поиску студенты не найдены. Очистите поиск или выберите другой уровень риска.")
            else:
                selected_student_id = st.selectbox(
                    "Карточка студента",
                    filtered_df["student_id"].tolist(),
                    key="teacher_student_card",
                )
                selected_student = filtered_df.loc[filtered_df["student_id"] == selected_student_id].iloc[0]
                st.info(selected_student["diagnostic_summary"])
                st.markdown("### Что советует система по этому студенту")
                render_recommendation_cards(get_student_recommendations(selected_student_id))

    with tabs[1]:
        st.markdown("### Посещаемость и средний балл")
        st.caption("Преподаватель вручную задаёт процент посещаемости и текущий средний балл студента. После сохранения риск и рекомендации пересчитываются автоматически, а студент видит обновлённые значения в своём кабинете.")
        if df.empty:
            st.info("Нет студентов для обновления показателей.")
        else:
            selected_student_id = st.selectbox(
                "Студент для обновления показателей",
                df["student_id"].tolist(),
                key="teacher_metrics_student",
            )
            selected_student = df.loc[df["student_id"] == selected_student_id].iloc[0]
            st.markdown(
                f"**{selected_student['student_name']}**  \n"
                f"Текущий средний балл: **{float(selected_student['average_grade']):.2f}**  \n"
                f"Текущая посещаемость: **{float(selected_student['attendance_rate']):.1f}%**"
            )
            with st.form("teacher_metrics_form", clear_on_submit=False):
                average_grade = st.number_input(
                    "Средний балл по всем оценкам",
                    min_value=2.0,
                    max_value=5.0,
                    value=float(selected_student["average_grade"]),
                    step=0.01,
                    format="%.2f",
                )
                attendance_rate = st.number_input(
                    "Посещаемость, %",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(selected_student["attendance_rate"]),
                    step=0.1,
                    format="%.1f",
                )
                submitted = st.form_submit_button("Сохранить показатели", width="stretch")
                if submitted:
                    ok, message = update_student_academic_metrics(
                        user["teacher_id"],
                        selected_student_id,
                        average_grade,
                        attendance_rate,
                    )
                    (st.success if ok else st.error)(message)
                    if ok:
                        st.rerun()

    with tabs[2]:
        st.markdown("### Регистрация студента прямо в вашу группу")
        st.caption("Новый студент автоматически попадёт в ваше учреждение и в вашу учебную группу.")
        with st.form("teacher_add_student_form", clear_on_submit=False):
            student_id = st.text_input("Идентификатор студента")
            full_name = st.text_input("ФИО студента")
            email = st.text_input("Электронная почта студента")
            course = st.selectbox("Курс", [1, 2, 3, 4, 5, 6], index=0, key="teacher_add_student_course")
            password = st.text_input("Стартовый пароль", value="Student123!", type="password")
            submitted = st.form_submit_button("Добавить студента", width="stretch")
            if submitted:
                ok, message = create_student_account_for_teacher(
                    user,
                    {
                        "student_id": student_id.strip(),
                        "full_name": full_name.strip(),
                        "email": email.strip(),
                        "course": int(course),
                        "password": password,
                    },
                )
                (st.success if ok else st.error)(message)
                if ok:
                    st.rerun()

    with tabs[3]:
        st.markdown("### Рассылка и личные сообщения")
        if df.empty:
            st.info("Сначала добавьте студентов, затем можно будет отправлять сообщения.")
        else:
            recipient_options = ["Вся моя группа"] + df.apply(lambda row: f"{row['student_id']} | {row['student_name']}", axis=1).tolist()
            with st.form("teacher_message_form", clear_on_submit=False):
                recipient_label = st.selectbox("Кому отправить", recipient_options)
                title = st.text_input("Тема сообщения")
                message = st.text_area("Текст сообщения", height=180)
                submitted = st.form_submit_button("Отправить сообщение", width="stretch")
                if submitted:
                    target_student_id = None if recipient_label == recipient_options[0] else recipient_label.split(" | ")[0]
                    sent_count = send_teacher_message(
                        user["teacher_id"],
                        title.strip() or "Сообщение преподавателя",
                        message.strip(),
                        target_student_id,
                    )
                    st.success(f"Сообщение отправлено. Получателей: {sent_count}.")
                    st.rerun()

        st.markdown("### История отправок")
        render_message_cards(sent_messages_df, role="teacher")

    with tabs[4]:
        st.markdown("### Наблюдения преподавателя")
        st.caption("Эти оценки и комментарий будут видны студенту в блоке «От преподавателя».")
        if df.empty:
            st.info("Нет студентов для диагностики.")
        else:
            selected_student_id = st.selectbox("Студент для наблюдения", df["student_id"].tolist(), key="teacher_feedback_student")
            selected_student = df.loc[df["student_id"] == selected_student_id].iloc[0]
            with st.form("teacher_feedback_form", clear_on_submit=False):
                activity_score = st.slider("Учебная активность", min_value=1, max_value=5, value=3)
                behavior_score = st.slider("Поведение и устойчивость", min_value=1, max_value=5, value=3)
                concern_level = st.slider("Степень обеспокоенности", min_value=1, max_value=5, value=2)
                observation_text = st.text_area(
                    "Что вы заметили у студента",
                    height=160,
                    placeholder="Например: стал уставать, хуже включается в работу, пропускает задания...",
                )
                submitted = st.form_submit_button("Сохранить наблюдение", width="stretch")
                if submitted:
                    record_teacher_feedback(
                        user["teacher_id"],
                        selected_student_id,
                        activity_score,
                        behavior_score,
                        concern_level,
                        observation_text,
                    )
                    st.success("Наблюдение сохранено, учтено в диагностике и уже доступно студенту.")
                    st.rerun()

            st.info(selected_student["diagnostic_summary"])
            if feedback_df.empty:
                st.info("Наблюдений пока нет.")
            else:
                display_feedback = feedback_df.rename(
                    columns={
                        "created_at": "Когда",
                        "student_id": "Идентификатор студента",
                        "student_name": "ФИО",
                        "activity_score": "Активность",
                        "behavior_score": "Поведение",
                        "concern_level": "Обеспокоенность",
                        "observation_text": "Комментарий",
                    }
                )
                st.dataframe(display_feedback, width="stretch", hide_index=True)

    if not alerts_df.empty:
        st.markdown("### Оповещения по вашей группе")
        render_alert_cards(alerts_df.head(12), empty_text="Сейчас новых сигналов нет.")
