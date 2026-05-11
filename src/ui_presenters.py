from __future__ import annotations

import pandas as pd
import streamlit as st

ALERT_TRANSLATIONS = {
    "Burnout Risk": "Риск выгорания",
    "AI Risk Score": "Общий риск",
    "Dropout Risk": "Риск отчисления",
    "Fail Subject Risk": "Риск академической неуспеваемости",
    "LMS Inactivity": "Низкая активность в системе",
    "Support": "Поддержка",
    "High": "Высокий",
    "Critical": "Критично",
    "Moderate": "Умеренный",
    "Medium": "Умеренный",
    "Low": "Низкий",
    "Execution failed on sql": "Ошибка выполнения SQL-запроса",
}


def _translate_alert_text(text: object) -> str:
    translated = str(text or "")
    for source, target in ALERT_TRANSLATIONS.items():
        translated = translated.replace(source, target)
    return translated


def render_recommendation_cards(recommendations_df: pd.DataFrame) -> None:
    if recommendations_df.empty:
        st.info("Рекомендации пока не сформированы.")
        return

    for _, row in recommendations_df.iterrows():
        st.markdown(
            f"""
            <div class="section-card">
                <div style="font-size:1.05rem;"><strong>Шаг {int(row["recommendation_rank"])}.</strong> {row["recommendation_text"]}</div>
                <div class="muted" style="margin-top:0.45rem;">Приоритет: {row["priority"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_alert_cards(alerts_df: pd.DataFrame, empty_text: str = "Сейчас важных сигналов нет.") -> None:
    if alerts_df.empty:
        st.info(empty_text)
        return

    for _, row in alerts_df.iterrows():
        title = _translate_alert_text(row.get("alert_type", "Сигнал"))
        severity = _translate_alert_text(row.get("severity", ""))
        message = _translate_alert_text(row.get("message", ""))
        timestamp = row.get("created_at", "")
        st.markdown(
            f"""
            <div class="section-card">
                <div style="font-size:1.1rem;"><strong>{title}</strong> <span class="muted">• {severity}</span></div>
                <div style="margin-top:0.45rem;">{message}</div>
                <div class="muted" style="margin-top:0.45rem;">{timestamp}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_message_cards(messages_df: pd.DataFrame, role: str) -> None:
    if messages_df.empty:
        st.info("Сообщений пока нет.")
        return

    for _, row in messages_df.iterrows():
        if role == "student":
            if row.get("sender_role") == "Student":
                subtitle = f"Вы написали преподавателю • {row.get('created_at', '')}"
            else:
                subtitle = f"От {row.get('teacher_name', 'преподавателя')} • {row.get('created_at', '')}"
        else:
            if row.get("sender_role") == "Student":
                subtitle = f"От студента {row.get('student_name', 'студента')} • {row.get('created_at', '')}"
            else:
                subtitle = f"Ваше сообщение для {row.get('student_name', 'студента')} • {row.get('created_at', '')}"
        st.markdown(
            f"""
            <div class="section-card">
                <div style="font-size:1.1rem;"><strong>{row.get("title", "Сообщение")}</strong></div>
                <div class="muted" style="margin-top:0.3rem;">{subtitle}</div>
                <div style="margin-top:0.6rem; white-space: pre-wrap;">{row.get("message", "")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_student_group_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("Список студентов пуст.")
        return

    display_df = df[
        [
            "student_id",
            "student_name",
            "group_name",
            "average_grade",
            "attendance_rate",
            "burnout_probability",
            "ai_risk_score",
            "ai_risk_group",
            "latest_test_name",
            "latest_test_severity",
        ]
    ].copy()
    display_df = display_df.rename(
        columns={
            "student_id": "Идентификатор студента",
            "student_name": "ФИО",
            "group_name": "Группа",
            "average_grade": "Средний балл",
            "attendance_rate": "Посещаемость, %",
            "burnout_probability": "Риск выгорания, %",
            "ai_risk_score": "Общий риск",
            "ai_risk_group": "Уровень риска",
            "latest_test_name": "Последний тест",
            "latest_test_severity": "Сигнал по тесту",
        }
    )
    display_df["Риск выгорания, %"] = (display_df["Риск выгорания, %"] * 100).round(1)
    display_df["Средний балл"] = display_df["Средний балл"].round(2)
    display_df["Посещаемость, %"] = display_df["Посещаемость, %"].round(1)
    display_df["Общий риск"] = display_df["Общий риск"].round(1)
    display_df["Последний тест"] = display_df["Последний тест"].replace("", "Нет данных")
    display_df["Сигнал по тесту"] = display_df["Сигнал по тесту"].replace("", "Нет данных")
    st.dataframe(display_df, width="stretch", hide_index=True)


def render_profile_facts(student: pd.Series) -> None:
    facts = [
        ("Учреждение", student.get("institution_name", "-")),
        ("Группа", student.get("group_name", "-")),
        ("Преподаватель", student.get("teacher_name", "не назначен")),
        ("Средний балл", f"{float(student.get('average_grade', 0)):.2f}"),
        ("Посещаемость", f"{float(student.get('attendance_rate', 0)):.1f}%"),
        ("Общий риск", f"{float(student.get('ai_risk_score', 0)):.1f}"),
    ]
    cols = st.columns(3)
    for index, (label, value) in enumerate(facts):
        cols[index % 3].markdown(
            f"""
            <div class="section-card">
                <div class="muted">{label}</div>
                <div style="font-size:1.25rem; margin-top:0.35rem;"><strong>{value}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _activity_caption(score: float) -> str:
    if score >= 4.5:
        return "очень высокая"
    if score >= 3.5:
        return "хорошая"
    if score >= 2.5:
        return "стабильная"
    if score >= 1.5:
        return "сниженная"
    return "низкая"


def _behavior_caption(score: float) -> str:
    if score >= 4.5:
        return "очень устойчивая"
    if score >= 3.5:
        return "хорошая"
    if score >= 2.5:
        return "в пределах нормы"
    if score >= 1.5:
        return "неустойчивая"
    return "требует внимания"


def _concern_caption(score: float) -> str:
    if score >= 4.5:
        return "нужен быстрый контакт"
    if score >= 3.5:
        return "повышенное внимание"
    if score >= 2.5:
        return "умеренный сигнал"
    if score >= 1.5:
        return "слабый сигнал"
    return "спокойная зона"


def _teacher_signal_summary(student: pd.Series) -> str:
    activity_score = float(student.get("activity_score", 3))
    behavior_score = float(student.get("behavior_score", 3))
    concern_level = float(student.get("concern_level", 2))

    notes: list[str] = []
    if activity_score <= 2:
        notes.append("преподаватель видит снижение учебной активности")
    elif activity_score >= 4:
        notes.append("преподаватель отмечает хорошую учебную активность")

    if behavior_score <= 2:
        notes.append("нужна дополнительная устойчивость к нагрузке")
    elif behavior_score >= 4:
        notes.append("поведение и устойчивость оцениваются положительно")

    if concern_level >= 4:
        notes.append("есть высокий приоритет для личного контакта")
    elif concern_level == 3:
        notes.append("куратор держит ситуацию под повышенным вниманием")
    elif concern_level <= 2:
        notes.append("сейчас ситуация выглядит относительно спокойной")

    if not notes:
        return "Преподаватель пока не оставил развернутый сигнал по вашей динамике."
    return "Сейчас " + "; ".join(notes) + "."


def _feedback_exists(student: pd.Series, feedback_history_df: pd.DataFrame | None = None) -> bool:
    if str(student.get("teacher_feedback_at") or "").strip():
        return True
    return feedback_history_df is not None and not feedback_history_df.empty


def _format_score_value(score: float | None, has_feedback: bool) -> str:
    if not has_feedback or score is None:
        return "Нет оценки"
    return f"{float(score):.0f}/5"


def _format_score_delta(current: float | None, previous: float | None, has_feedback: bool) -> str | None:
    if not has_feedback or current is None or previous is None:
        return None
    delta = float(current) - float(previous)
    if abs(delta) < 0.01:
        return "без изменений"
    return f"{delta:+.0f} к прошлой отметке"


def _render_teacher_dynamics(feedback_history_df: pd.DataFrame | None) -> None:
    if feedback_history_df is None or len(feedback_history_df) < 2:
        return

    latest = feedback_history_df.iloc[0]
    previous = feedback_history_df.iloc[1]
    st.markdown("### Динамика относительно прошлой отметки")
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Активность",
        f"{int(latest['activity_score'])}/5",
        delta=_format_score_delta(latest["activity_score"], previous["activity_score"], True),
    )
    col2.metric(
        "Устойчивость",
        f"{int(latest['behavior_score'])}/5",
        delta=_format_score_delta(latest["behavior_score"], previous["behavior_score"], True),
    )
    col3.metric(
        "Внимание куратора",
        f"{int(latest['concern_level'])}/5",
        delta=_format_score_delta(latest["concern_level"], previous["concern_level"], True),
    )


def render_teacher_view_for_student(
    student: pd.Series,
    messages_df: pd.DataFrame | None = None,
    feedback_history_df: pd.DataFrame | None = None,
) -> None:
    teacher_name = str(student.get("teacher_name") or "").strip()
    if not teacher_name:
        st.info("Преподаватель для вас пока не назначен, поэтому персональных отметок ещё нет.")
        return

    feedback_at = str(student.get("teacher_feedback_at") or "").strip()
    observation_text = str(student.get("observation_text") or "").strip()
    latest_teacher_message = None
    if messages_df is not None and not messages_df.empty:
        teacher_messages = messages_df.loc[messages_df["sender_role"] != "Student"]
        if not teacher_messages.empty:
            latest_teacher_message = teacher_messages.sort_values("created_at").iloc[-1]
    has_feedback = _feedback_exists(student, feedback_history_df)

    st.markdown("### Что отметил преподаватель")
    if has_feedback and feedback_at:
        st.caption(f"Последнее наблюдение преподавателя {teacher_name}: {feedback_at}")
    elif has_feedback:
        st.caption(f"В разделе собраны последние оценки и комментарии преподавателя {teacher_name}.")
    else:
        st.caption(f"Преподаватель {teacher_name} пока не заполнял персональное наблюдение. Здесь появятся его оценки и комментарии, как только он их добавит.")

    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    metric_col1.metric("Средний балл", f"{float(student.get('average_grade', 0)):.2f}")
    metric_col2.metric("Посещаемость", f"{float(student.get('attendance_rate', 0)):.1f}%")
    metric_col3.metric("Активность", _format_score_value(student.get("activity_score"), has_feedback))
    metric_col4.metric("Устойчивость", _format_score_value(student.get("behavior_score"), has_feedback))
    metric_col5.metric("Внимание куратора", _format_score_value(student.get("concern_level"), has_feedback))

    summary_col1, summary_col2, summary_col3 = st.columns(3)
    if has_feedback:
        summary_col1.markdown(
            f"""
            <div class="section-card">
                <div class="muted">Учебная активность</div>
                <div style="font-size:1.15rem; margin-top:0.35rem;"><strong>{_activity_caption(float(student.get('activity_score', 3)))}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        summary_col2.markdown(
            f"""
            <div class="section-card">
                <div class="muted">Поведение и устойчивость</div>
                <div style="font-size:1.15rem; margin-top:0.35rem;"><strong>{_behavior_caption(float(student.get('behavior_score', 3)))}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        summary_col3.markdown(
            f"""
            <div class="section-card">
                <div class="muted">Оценка ситуации преподавателем</div>
                <div style="font-size:1.15rem; margin-top:0.35rem;"><strong>{_concern_caption(float(student.get('concern_level', 2)))}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Что это значит")
        st.info(_teacher_signal_summary(student))
        _render_teacher_dynamics(feedback_history_df)
    else:
        summary_col1.info("Активность пока не оценена преподавателем.")
        summary_col2.info("Устойчивость пока не оценена преподавателем.")
        summary_col3.info("Персональный уровень внимания пока не выставлен.")
        st.markdown("### Что это значит")
        st.info("Сейчас студент видит только учебные показатели. Как только преподаватель заполнит наблюдение, здесь появится персональная аналитика по его оценке.")

    st.markdown("### Комментарий преподавателя")
    if observation_text:
        st.markdown(
            f"""
            <div class="section-card">
                <div style="white-space: pre-wrap;">{observation_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Текстового комментария пока нет. Когда преподаватель добавит наблюдение, оно появится здесь.")

    if feedback_history_df is not None and not feedback_history_df.empty:
        st.markdown("### История отметок преподавателя")
        display_feedback = feedback_history_df.copy()
        display_feedback["activity_score"] = display_feedback["activity_score"].map(lambda value: f"{int(value)}/5")
        display_feedback["behavior_score"] = display_feedback["behavior_score"].map(lambda value: f"{int(value)}/5")
        display_feedback["concern_level"] = display_feedback["concern_level"].map(lambda value: f"{int(value)}/5")
        display_feedback = display_feedback.rename(
            columns={
                "created_at": "Когда",
                "teacher_name": "Преподаватель",
                "activity_score": "Активность",
                "behavior_score": "Устойчивость",
                "concern_level": "Внимание куратора",
                "observation_text": "Комментарий",
            }
        )
        display_feedback["Комментарий"] = display_feedback["Комментарий"].replace("", "Без комментария")
        st.dataframe(display_feedback, width="stretch", hide_index=True)

    st.markdown("### Последнее сообщение")
    if latest_teacher_message is None:
        st.info("Личных сообщений от преподавателя пока нет.")
    else:
        st.markdown(
            f"""
            <div class="section-card">
                <div style="font-size:1.05rem;"><strong>{latest_teacher_message.get("title", "Сообщение преподавателя")}</strong></div>
                <div class="muted" style="margin-top:0.3rem;">{latest_teacher_message.get("created_at", "")}</div>
                <div style="margin-top:0.6rem; white-space: pre-wrap;">{latest_teacher_message.get("message", "")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
