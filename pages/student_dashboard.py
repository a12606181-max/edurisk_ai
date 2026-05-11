from __future__ import annotations

import streamlit as st

from src.pi_assistant import assistant_is_configured, generate_pi_assistant_reply
from src.platform_repository import (
    clear_assistant_conversation,
    get_alerts,
    get_assistant_conversation,
    list_student_assessments,
    list_feedback_for_student,
    get_student_checkins,
    get_student_recommendations,
    list_messages_for_user,
    load_students_dataframe,
    record_student_checkin,
    record_student_assessment,
    save_assistant_message,
    send_student_message,
)
from src.student_tests import LIKERT_OPTIONS, TEST_DEFINITIONS, get_test_definition
from src.ui_presenters import (
    render_alert_cards,
    render_message_cards,
    render_profile_facts,
    render_recommendation_cards,
    render_teacher_view_for_student,
)
from src.visualizations import plot_student_weekly_wellbeing

MODEL_OPTIONS = [
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "o4-mini",
    "o3",
    "o3-mini",
    "o1",
]


def render_student_dashboard(user: dict) -> None:
    student_df = load_students_dataframe(user=user)
    if student_df.empty:
        st.warning("Профиль студента пока недоступен.")
        return

    student = student_df.iloc[0]
    recommendations_df = get_student_recommendations(student["student_id"])
    alerts_df = get_alerts(user=user)
    messages_df = list_messages_for_user(user)
    feedback_history_df = list_feedback_for_student(student["student_id"])
    checkins_df = get_student_checkins(student["student_id"])
    conversation_df = get_assistant_conversation(student["student_id"])
    assessments_df = list_student_assessments(student["student_id"])

    st.markdown("## Кабинет студента")
    st.caption(
        f"{student['institution_name']} • группа {student['group_name']} • курс {int(student['course'])} • "
        f"преподаватель: {student.get('teacher_name') or 'ещё не назначен'}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Общий риск", f"{student['ai_risk_score']:.1f}")
    k2.metric("Риск выгорания", f"{student['burnout_probability'] * 100:.1f}%")
    k3.metric("Посещаемость", f"{student['attendance_rate']:.1f}%")
    k4.metric("Приоритет поддержки", student["intervention_priority"])

    tabs = st.tabs(["Мой профиль", "От преподавателя", "Самочувствие", "Тесты", "Сообщения", "ИИ-ассистент"])

    with tabs[0]:
        render_profile_facts(student)
        st.info(student["diagnostic_summary"])
        st.markdown("### Что система советует сделать")
        render_recommendation_cards(recommendations_df)
        st.markdown("### Что важно сейчас")
        render_alert_cards(alerts_df, empty_text="Сейчас ничего критичного нет.")

    with tabs[1]:
        render_teacher_view_for_student(student, messages_df, feedback_history_df)

    with tabs[2]:
        st.markdown("### Еженедельная отметка самочувствия")
        with st.form("student_checkin_form", clear_on_submit=False):
            energy_level = st.slider("Сколько у вас сил", min_value=1, max_value=5, value=3)
            stress_level = st.slider("Уровень стресса", min_value=1, max_value=5, value=3)
            mood_level = st.slider("Настроение", min_value=1, max_value=5, value=3)
            workload_level = st.slider("Нагрузка по учёбе", min_value=1, max_value=5, value=3)
            burnout_test_score = st.slider("Самооценка признаков выгорания", min_value=0, max_value=100, value=50)
            fatigue_test_score = st.slider("Самооценка усталости", min_value=0, max_value=100, value=50)
            notes = st.text_area(
                "Что вы хотите отметить за эту неделю",
                height=160,
                placeholder="Например: тяжело концентрироваться, не успеваю по предмету, устал...",
            )
            submitted = st.form_submit_button("Сохранить самочувствие", width="stretch")
            if submitted:
                record_student_checkin(
                    student["student_id"],
                    energy_level,
                    stress_level,
                    mood_level,
                    workload_level,
                    burnout_test_score,
                    fatigue_test_score,
                    notes,
                )
                st.success("Отметка самочувствия сохранена.")
                st.rerun()

        if checkins_df.empty:
            st.info("Вы ещё не заполняли недельную отметку.")
        else:
            chart_df = checkins_df.head(8).sort_values("created_at")
            st.plotly_chart(plot_student_weekly_wellbeing(chart_df), width="stretch")
            display_checkins = checkins_df.rename(
                columns={
                    "week_label": "Неделя",
                    "energy_level": "Силы",
                    "stress_level": "Стресс",
                    "mood_level": "Настроение",
                    "workload_level": "Нагрузка",
                    "burnout_test_score": "Тест выгорания",
                    "fatigue_test_score": "Тест усталости",
                    "notes": "Комментарий",
                    "created_at": "Когда",
                }
            )
            st.dataframe(display_checkins, width="stretch", hide_index=True)

    with tabs[3]:
        st.markdown("### Студенческие тесты")
        test_label_map = {definition["name"]: code for code, definition in TEST_DEFINITIONS.items()}
        selected_test_name = st.selectbox("Выберите тест", list(test_label_map.keys()))
        selected_test_code = test_label_map[selected_test_name]
        selected_test = get_test_definition(selected_test_code)

        with st.form(f"assessment_form_{selected_test_code}", clear_on_submit=False):
            answers: list[int] = []
            for index, question in enumerate(selected_test["questions"], start=1):
                answer = st.radio(
                    f"{index}. {question}",
                    list(LIKERT_OPTIONS.keys()),
                    format_func=lambda value: LIKERT_OPTIONS[value],
                    horizontal=False,
                    key=f"{selected_test_code}_{index}",
                )
                answers.append(int(answer))
            submitted = st.form_submit_button("Завершить тест", width="stretch")
            if submitted:
                result = record_student_assessment(student["student_id"], selected_test_code, answers)
                st.success(
                    f"Тест завершён: {result['test_name']}. Результат: {result['score']} из {result['max_score']}. Уровень: {result['severity']}."
                )
                st.rerun()

        if assessments_df.empty:
            st.info("Пока ни один тест не пройден.")
        else:
            display_assessments = assessments_df.rename(
                columns={
                    "test_name": "Название теста",
                    "score": "Баллы",
                    "max_score": "Максимум",
                    "severity": "Уровень сигнала",
                    "created_at": "Когда",
                }
            )
            st.dataframe(display_assessments, width="stretch", hide_index=True)

    with tabs[4]:
        st.markdown("### Переписка с преподавателем")
        render_message_cards(messages_df, role="student")
        with st.form("student_message_form", clear_on_submit=True):
            title = st.text_input("Тема сообщения преподавателю")
            message = st.text_area("Текст сообщения преподавателю", height=140)
            submitted = st.form_submit_button("Отправить преподавателю", width="stretch")
            if submitted and message.strip():
                ok, info = send_student_message(
                    student["student_id"],
                    title.strip() or "Сообщение от студента",
                    message.strip(),
                )
                (st.success if ok else st.error)(info)
                if ok:
                    st.rerun()

    with tabs[5]:
        st.markdown("### ИИ-ассистент")
        api_col1, api_col2 = st.columns([0.72, 0.28])
        with api_col1:
            api_key_input = st.text_input(
                "Ключ доступа OpenAI",
                type="password",
                value=st.session_state.get("openai_api_key", ""),
                key="openai_api_key_input",
                help="Нужен для работы внешней нейросети. Ключ хранится только в текущей сессии браузера.",
            )
            if api_key_input != st.session_state.get("openai_api_key", ""):
                st.session_state["openai_api_key"] = api_key_input.strip()
        with api_col2:
            model_name = st.selectbox(
                "Модель",
                MODEL_OPTIONS,
                index=MODEL_OPTIONS.index(st.session_state.get("openai_model", "gpt-4.1-mini")) if st.session_state.get("openai_model", "gpt-4.1-mini") in MODEL_OPTIONS else 4,
                key="openai_model_select",
            )
            st.session_state["openai_model"] = model_name

        if assistant_is_configured(st.session_state.get("openai_api_key")):
            st.caption("Подключён внешний ИИ-ассистент. Ответы формируются нейросетью.")
        else:
            st.warning("Чтобы ассистент работал как внешняя нейросеть, введите действующий ключ доступа OpenAI.")

        controls_col1, controls_col2 = st.columns(2)
        with controls_col1:
            if st.button("Очистить переписку с ИИ", width="stretch"):
                clear_assistant_conversation(student["student_id"])
                st.rerun()
        with controls_col2:
            st.caption(f"Выбрана модель: {st.session_state.get('openai_model', 'gpt-4.1-mini')}")

        with st.form("ai_assistant_form", clear_on_submit=True):
            user_message = st.text_area("Ваше сообщение", height=140)
            submitted = st.form_submit_button("Отправить", width="stretch")
            if submitted and user_message.strip():
                save_assistant_message(student["student_id"], "student", user_message)
                history = conversation_df.to_dict("records") if not conversation_df.empty else []
                assistant_message, used_llm = generate_pi_assistant_reply(
                    user_message,
                    student.to_dict(),
                    history=history,
                    api_key=st.session_state.get("openai_api_key"),
                    model=st.session_state.get("openai_model"),
                )
                if used_llm:
                    assistant_message = f"{assistant_message}\n\n[Ответ сформирован внешним ИИ.]"
                else:
                    assistant_message = f"{assistant_message}\n\n[Не удалось использовать внешний ИИ. Проверьте ключ доступа и сеть.]"
                save_assistant_message(student["student_id"], "assistant", assistant_message)
                st.rerun()

        if conversation_df.empty:
            st.info("Диалог пока пуст.")
        else:
            for _, row in conversation_df.iterrows():
                author = "Вы" if row["author_role"] == "student" else "ИИ-ассистент"
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div><strong>{author}</strong></div>
                        <div style="margin-top:0.55rem; white-space: pre-wrap;">{row['message']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
