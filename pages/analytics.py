from __future__ import annotations

import pandas as pd
import streamlit as st

from src.contest_tools import (
    build_research_snapshot,
    build_research_summary_markdown,
    build_student_report_markdown,
    simulate_student_scenario,
)
from src.data_generator import COLUMN_BOUNDS
from src.explainability import explain_student_risk, top_global_features
from src.model_training import compare_models_table
from src.platform_repository import get_student_recommendations, list_feedback_for_student, list_messages_for_user, load_students_dataframe
from src.preprocessing import DISPLAY_LABELS
from src.ui_presenters import render_recommendation_cards, render_teacher_view_for_student
from src.visualizations import (
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_model_comparison,
    plot_probability_gauge,
    plot_risk_component_breakdown,
    plot_student_radar,
    plot_student_vs_group,
)

SIMULATION_FIELDS = [
    ("attendance_rate", "Посещаемость, %"),
    ("average_grade", "Средний балл"),
    ("missed_deadlines", "Пропущенные дедлайны"),
    ("lms_activity", "Активность на платформе"),
    ("inactive_days", "Дней без активности"),
    ("stress_score", "Уровень стресса"),
    ("engagement_score", "Вовлечённость"),
]


def render_ai_analytics(user: dict, bundle: dict) -> None:
    df = load_students_dataframe(user=None if user["role"] == "Admin" else user)
    st.markdown("## ИИ-аналитика и исследование")

    if df.empty:
        st.info("Недостаточно данных для аналитики.")
        return

    if user["role"] in {"Admin", "Teacher"}:
        overview_tab, scenario_tab, contest_tab = st.tabs(["Исследование", "Сценарии", "Конкурсная подача"])
        with overview_tab:
            _render_research_overview(df, bundle)
        with scenario_tab:
            _render_scenario_lab(df, bundle, user)
        with contest_tab:
            _render_competition_positioning(df, bundle)
    else:
        personal_tab, teacher_tab, export_tab = st.tabs(["Моя аналитика", "Что поставил преподаватель", "Отчёт"])
        with personal_tab:
            _render_student_analytics(df.iloc[0], df, bundle)
        with teacher_tab:
            _render_teacher_feedback_view(df.iloc[0], user)
        with export_tab:
            _render_student_export(df.iloc[0], bundle)


def render_student_profile_page(user: dict, bundle: dict) -> None:
    scope_df = load_students_dataframe(user=None if user["role"] == "Admin" else user)
    if scope_df.empty:
        st.info("Нет доступных профилей студентов.")
        return

    if user["role"] == "Student":
        student = scope_df.iloc[0]
    else:
        labels_df = scope_df[["student_id", "student_name"]].drop_duplicates()
        selected_label = st.selectbox(
            "Выберите студента",
            labels_df.apply(lambda row: f"{row['student_id']} • {row['student_name']}", axis=1).tolist(),
        )
        selected_student_id = selected_label.split(" • ")[0]
        student = scope_df.loc[scope_df["student_id"] == selected_student_id].iloc[0]

    st.markdown("## Профиль студента")
    st.caption(f"{student['student_name']} • {student['group_name']} • группа риска: {student['ai_risk_group']}")
    _render_student_analytics(student, scope_df, bundle)
    _render_student_export(student, bundle)


def _render_research_overview(df: pd.DataFrame, bundle: dict) -> None:
    snapshot = build_research_snapshot(bundle, df)
    comparison_df = snapshot["comparison_df"]
    best_models_df = snapshot["best_models_df"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Студентов в выборке", snapshot["student_count"])
    k2.metric("Признаков", snapshot["feature_count"])
    k3.metric("Средний F1 лучших моделей", f"{snapshot['average_best_f1']:.3f}")
    k4.metric("Среднее качество моделей (ROC-AUC)", f"{snapshot['average_best_roc_auc']:.3f}")

    st.plotly_chart(plot_model_comparison(comparison_df), width="stretch")

    left, right = st.columns(2)
    left.plotly_chart(plot_correlation_heatmap(df), width="stretch")
    right.plotly_chart(
        plot_feature_importance(
            snapshot["top_features"],
            "Глобальные факторы риска по всем задачам",
            top_n=7,
        ),
        width="stretch",
    )

    st.markdown("### Лучшие модели по задачам")
    display_best = best_models_df[
        ["target_name", "model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ].rename(
        columns={
            "target_name": "Задача",
            "model_name": "Лучшая модель",
            "accuracy": "Точность классификации",
            "precision": "Точность положительного класса",
            "recall": "Полнота",
            "f1_score": "F1-мера",
            "roc_auc": "Площадь под ROC-кривой",
        }
    )
    st.dataframe(display_best, width="stretch", hide_index=True)

    with st.expander("Матрицы ошибок и сравнение всех моделей"):
        st.dataframe(comparison_df, width="stretch", hide_index=True)
        for target_key, target_meta in bundle["models_by_target"].items():
            best_name = target_meta["best_model_name"]
            st.plotly_chart(
                plot_confusion_matrix(
                    target_meta["all_models"][best_name]["confusion_matrix"],
                    f"{target_meta['target_name']} • {best_name}",
                ),
                width="stretch",
            )

    metrics_csv = comparison_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Скачать таблицу метрик моделей в формате CSV",
        data=metrics_csv,
        file_name="edurisk_model_metrics.csv",
        mime="text/csv",
        width="stretch",
    )


def _render_competition_positioning(df: pd.DataFrame, bundle: dict) -> None:
    snapshot = build_research_snapshot(bundle, df)
    research_summary = build_research_summary_markdown(snapshot)
    top_factors = top_global_features(bundle, top_n=5)

    st.markdown("### Почему эта работа сильнее обычного дашборда")
    st.markdown(
        """
        <div class="section-card">
            <strong>1. Есть аналитическая постановка задачи.</strong><br>
            Система прогнозирует не один показатель, а сразу несколько рисков: отчисление, выгорание и провал дисциплины.<br><br>
            <strong>2. Есть сравнение моделей и метрик.</strong><br>
            Работа показывает не только результат, но и исследовательский подход: сравнение алгоритмов, качества и факторов риска.<br><br>
            <strong>3. Есть прикладной сценарий использования.</strong><br>
            Администратор, преподаватель и студент получают разные представления аналитики и могут действовать по результатам прогноза.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.markdown("### Практическая ценность")
        st.success(
            "Проект переводит работу со студентами из реактивного формата в проактивный: риск можно увидеть заранее, "
            "объяснить его факторы и предложить персональные действия."
        )
        st.markdown("### Что особенно важно для жюри")
        for feature, value in top_factors.items():
            st.write(f"• {DISPLAY_LABELS.get(feature, feature)}: вклад {value:.3f}")
    with right:
        st.markdown("### Чего пока не хватает научной версии")
        st.warning(
            "Сейчас проект особенно силён как прототип и аналитическая платформа. Для исследовательской версии следующего уровня "
            "нужны реальные обезличенные данные, пилот в учебной группе и оценка изменений после интервенций."
        )
        st.markdown("### Как это честно подать")
        st.write("• Указать, что текущий датасет демонстрационный или синтетический, если это так.")
        st.write("• Показать архитектуру, метрики, интерпретацию модели и сценарий применения.")
        st.write("• Сформулировать следующий этап как пилот на реальных данных.")

    st.download_button(
        "Скачать исследовательскую сводку в текстовом формате",
        data=research_summary.encode("utf-8"),
        file_name="edurisk_research_summary.md",
        mime="text/markdown",
        width="stretch",
    )


def _render_student_analytics(student: pd.Series, scope_df: pd.DataFrame, bundle: dict) -> None:
    explanation = explain_student_risk(student, bundle)
    recommendations_df = get_student_recommendations(student["student_id"])
    group_df = scope_df.loc[scope_df["group_name"] == student["group_name"]]

    metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
    metrics_col1.metric("Индекс риска", f"{student['ai_risk_score']:.1f}")
    metrics_col2.metric("Посещаемость", f"{student['attendance_rate']:.1f}%")
    metrics_col3.metric("Активность на платформе", f"{student['lms_activity']:.1f}")
    metrics_col4.metric("Средний балл", f"{student['average_grade']:.2f}")

    visual_col1, visual_col2 = st.columns(2)
    visual_col1.plotly_chart(plot_student_radar(student), width="stretch")
    visual_col2.plotly_chart(plot_risk_component_breakdown(student), width="stretch")

    compare_col1, compare_col2 = st.columns(2)
    compare_col1.plotly_chart(plot_student_vs_group(student, group_df), width="stretch")
    compare_col2.markdown("### Диагностическая интерпретация")
    compare_col2.info(explanation["narrative"])
    compare_col2.write(student.get("diagnostic_summary", ""))

    gauge_col1, gauge_col2, gauge_col3 = st.columns(3)
    gauge_col1.plotly_chart(plot_probability_gauge(student["dropout_probability"], "Риск отчисления", "#fb923c"), width="stretch")
    gauge_col2.plotly_chart(plot_probability_gauge(student["burnout_probability"], "Риск выгорания", "#14b8a6"), width="stretch")
    gauge_col3.plotly_chart(plot_probability_gauge(student["fail_subject_probability"], "Риск провала дисциплины", "#3b82f6"), width="stretch")

    factor_col1, factor_col2 = st.columns(2)
    factor_col1.markdown("### Факторы, которые повышают риск")
    if explanation["top_factors"]:
        factor_col1.dataframe(pd.DataFrame(explanation["top_factors"]), width="stretch", hide_index=True)
    else:
        factor_col1.info("Критичные факторы риска не выявлены.")

    factor_col2.markdown("### Защитные факторы")
    if explanation["protective_factors"]:
        factor_col2.dataframe(pd.DataFrame(explanation["protective_factors"]), width="stretch", hide_index=True)
    else:
        factor_col2.info("Выраженных защитных факторов пока нет.")

    st.markdown("### Персональные рекомендации")
    render_recommendation_cards(recommendations_df)


def _render_teacher_feedback_view(student: pd.Series, user: dict) -> None:
    messages_df = list_messages_for_user(user)
    feedback_history_df = list_feedback_for_student(student["student_id"])
    st.markdown("### Оценка преподавателя")
    st.caption(
        "Здесь собраны оценки и комментарии преподавателя по вашей учебной активности, устойчивости и текущим учебным показателям."
    )
    render_teacher_view_for_student(student, messages_df, feedback_history_df)


def _render_scenario_lab(df: pd.DataFrame, bundle: dict, user: dict) -> None:
    if user["role"] == "Student":
        student = df.iloc[0]
    else:
        student_labels = df[["student_id", "student_name"]].drop_duplicates()
        selected_label = st.selectbox(
            "Студент для сценарного анализа",
            student_labels.apply(lambda row: f"{row['student_id']} • {row['student_name']}", axis=1).tolist(),
            key="scenario_student",
        )
        selected_student_id = selected_label.split(" • ")[0]
        student = df.loc[df["student_id"] == selected_student_id].iloc[0]

    st.markdown("### Сценарный симулятор")
    st.caption(
        "Здесь можно показать, как изменится риск, если улучшить учебные показатели или снизить признаки перегрузки. "
        "Это один из самых убедительных блоков для конкурсной демонстрации."
    )

    edited_values: dict[str, float] = {}
    slider_columns = st.columns(2)
    for index, (feature, label) in enumerate(SIMULATION_FIELDS):
        lower, upper = COLUMN_BOUNDS[feature]
        step = 1 if feature in {"missed_deadlines", "inactive_days"} else 0.1
        edited_values[feature] = slider_columns[index % 2].slider(
            label,
            min_value=float(lower),
            max_value=float(upper),
            value=float(student[feature]),
            step=float(step),
            key=f"scenario_{student['student_id']}_{feature}",
        )

    scenario_student = simulate_student_scenario(student, bundle, edited_values)

    before_after_col1, before_after_col2, before_after_col3, before_after_col4 = st.columns(4)
    before_after_col1.metric(
        "Индекс риска",
        f"{scenario_student['ai_risk_score']:.1f}",
        delta=f"{scenario_student['ai_risk_score'] - float(student['ai_risk_score']):+.1f}",
    )
    before_after_col2.metric(
        "Отчисление",
        f"{scenario_student['dropout_probability'] * 100:.1f}%",
        delta=f"{(scenario_student['dropout_probability'] - float(student['dropout_probability'])) * 100:+.1f} п.п.",
    )
    before_after_col3.metric(
        "Выгорание",
        f"{scenario_student['burnout_probability'] * 100:.1f}%",
        delta=f"{(scenario_student['burnout_probability'] - float(student['burnout_probability'])) * 100:+.1f} п.п.",
    )
    before_after_col4.metric("Приоритет поддержки", scenario_student["intervention_priority"])

    chart_col1, chart_col2 = st.columns(2)
    scenario_key_prefix = f"scenario_breakdown_{student['student_id']}"
    chart_col1.plotly_chart(
        plot_risk_component_breakdown(student),
        width="stretch",
        key=f"{scenario_key_prefix}_current",
    )
    chart_col1.caption("Текущий риск-профиль")
    chart_col2.plotly_chart(
        plot_risk_component_breakdown(scenario_student),
        width="stretch",
        key=f"{scenario_key_prefix}_simulated",
    )
    chart_col2.caption("Сценарный риск-профиль после изменений")

    if float(scenario_student["ai_risk_score"]) < float(student["ai_risk_score"]):
        st.success(
            f"Сценарий показывает снижение общего риска на {float(student['ai_risk_score']) - float(scenario_student['ai_risk_score']):.1f} балла."
        )
    elif float(scenario_student["ai_risk_score"]) > float(student["ai_risk_score"]):
        st.warning(
            f"В этом сценарии риск растёт на {float(scenario_student['ai_risk_score']) - float(student['ai_risk_score']):.1f} балла."
        )
    else:
        st.info("Риск по этому сценарию почти не меняется.")


def _render_student_export(student: pd.Series, bundle: dict) -> None:
    explanation = explain_student_risk(student, bundle)
    recommendations_df = get_student_recommendations(student["student_id"])
    report_text = build_student_report_markdown(student, recommendations_df, explanation)

    st.markdown("### Экспорт результата")
    st.download_button(
        "Скачать отчёт по студенту в текстовом формате",
        data=report_text.encode("utf-8"),
        file_name=f"{student['student_id']}_analytics_report.md",
        mime="text/markdown",
        width="stretch",
    )
