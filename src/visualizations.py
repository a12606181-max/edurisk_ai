from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import DISPLAY_LABELS

RISK_COLORS = {
    "Низкий риск": "#2e8b57",
    "Умеренный риск": "#c2891f",
    "Высокий риск": "#c55a11",
    "Критический риск": "#a61c1c",
}

COMPONENT_LABELS = {
    "component_dropout": "Отчисление",
    "component_burnout": "Выгорание",
    "component_fail_subject": "Провал дисциплины",
    "component_attendance": "Посещаемость",
    "component_gpa": "Средний балл",
    "component_lms": "Активность на платформе",
    "component_deadlines": "Дедлайны",
    "component_inactivity": "Периоды без активности",
}


def _theme_palette() -> dict[str, str]:
    dark_mode = st.session_state.get("dark_mode", True)
    if dark_mode:
        return {
            "text": "#f8f1fb",
            "muted": "#dbc9e6",
            "grid": "rgba(248, 241, 251, 0.12)",
            "bar": "#cab1dd",
            "bar_soft": "#8f5fab",
            "accent": "#e7d7f1",
            "accent_fill": "rgba(201, 175, 219, 0.24)",
            "group": "#a986bc",
            "gauge_low": "#6f4f84",
            "gauge_mid": "#8b66a1",
            "gauge_high": "#a779bc",
        }
    return {
        "text": "#261f42",
        "muted": "#746d94",
        "grid": "rgba(116, 88, 246, 0.12)",
        "bar": "#7458f6",
        "bar_soft": "#d8d0ff",
        "accent": "#6246ea",
        "accent_fill": "rgba(116, 88, 246, 0.18)",
        "group": "#b0a3f5",
        "gauge_low": "#d9f1e2",
        "gauge_mid": "#f7e8c8",
        "gauge_high": "#f8d7db",
    }


def _apply_layout(figure: go.Figure, title: str) -> go.Figure:
    palette = _theme_palette()
    figure.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=74, b=24),
        font=dict(family="Segoe UI, Trebuchet MS, sans-serif", size=15, color=palette["text"]),
        legend_title_text="",
        title_font=dict(size=22, color=palette["text"]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=palette["text"])),
        xaxis=dict(
            gridcolor=palette["grid"],
            zerolinecolor=palette["grid"],
            tickfont=dict(color=palette["text"]),
            title_font=dict(color=palette["text"]),
        ),
        yaxis=dict(
            gridcolor=palette["grid"],
            zerolinecolor=palette["grid"],
            tickfont=dict(color=palette["text"]),
            title_font=dict(color=palette["text"]),
        ),
    )
    figure.update_annotations(font_color=palette["text"])
    return figure


def plot_risk_distribution(df: pd.DataFrame, title: str = "Распределение студентов по уровням риска") -> go.Figure:
    counts = (
        df["ai_risk_group"]
        .value_counts()
        .reindex(["Низкий риск", "Умеренный риск", "Высокий риск", "Критический риск"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Уровень риска", "Студентов"]
    figure = px.bar(
        counts,
        x="Уровень риска",
        y="Студентов",
        color="Уровень риска",
        text="Студентов",
        color_discrete_map=RISK_COLORS,
    )
    figure.update_traces(marker_line_width=0, textfont_color=_theme_palette()["text"])
    return _apply_layout(figure, title)


def plot_group_average_risk(df: pd.DataFrame, title: str = "Средний риск по группам") -> go.Figure:
    palette = _theme_palette()
    grouped = (
        df.groupby("group_name", as_index=False)
        .agg(
            average_risk=("ai_risk_score", "mean"),
            students=("student_id", "count"),
        )
        .sort_values("average_risk", ascending=False)
    )
    figure = px.bar(
        grouped,
        x="group_name",
        y="average_risk",
        text="students",
        color="average_risk",
        color_continuous_scale=[palette["bar_soft"], palette["bar"]],
    )
    figure.update_coloraxes(showscale=False)
    figure.update_traces(marker_line_width=0, textfont_color=palette["text"])
    figure.update_xaxes(title="Группа")
    figure.update_yaxes(title="Средний риск")
    return _apply_layout(figure, title)


def plot_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    palette = _theme_palette()
    chart_df = comparison_df.rename(
        columns={
            "target_name": "Задача",
            "model_name": "Модель",
            "f1_score": "F1-мера",
            "accuracy": "Точность классификации",
            "precision": "Точность положительного класса",
            "recall": "Полнота",
            "roc_auc": "ROC-AUC",
        }
    )
    figure = px.bar(
        chart_df,
        x="Задача",
        y="F1-мера",
        color="Модель",
        barmode="group",
        text_auto=".2f",
        hover_data=["Точность классификации", "Точность положительного класса", "Полнота", "ROC-AUC", "is_best"],
        color_discrete_sequence=[palette["bar"], palette["bar_soft"], palette["group"], palette["accent"]],
    )
    figure.update_traces(textfont_color=palette["text"])
    figure.update_yaxes(title="F1-мера", range=[0, 1])
    figure.update_xaxes(title="Целевая задача")
    return _apply_layout(figure, "Сравнение моделей по F1-мере")


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    palette = _theme_palette()
    columns = [
        "average_grade",
        "attendance_rate",
        "missed_deadlines",
        "lms_activity",
        "inactive_days",
        "stress_score",
        "engagement_score",
        "dropout_probability",
        "burnout_probability",
        "fail_subject_probability",
        "ai_risk_score",
    ]
    available_columns = [column for column in columns if column in df.columns]
    correlation = df[available_columns].corr(numeric_only=True).round(2)
    labels = [DISPLAY_LABELS.get(column, column.replace("_", " ")) for column in correlation.columns]

    figure = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmid=0,
            text=correlation.values,
            texttemplate="%{text}",
            textfont={"color": palette["text"]},
            hovertemplate="%{x}<br>%{y}<br>Корреляция: %{z}<extra></extra>",
        )
    )
    return _apply_layout(figure, "Корреляции факторов и рисков")


def plot_feature_importance(importance_data: pd.Series | dict, title: str, top_n: int = 10) -> go.Figure:
    palette = _theme_palette()
    importance = pd.Series(importance_data, dtype=float).sort_values(ascending=True).tail(top_n)
    chart_df = pd.DataFrame(
        {
            "Фактор": [DISPLAY_LABELS.get(column, column.replace("_", " ")) for column in importance.index],
            "Важность": importance.values,
        }
    )
    figure = px.bar(
        chart_df,
        x="Важность",
        y="Фактор",
        orientation="h",
        color="Важность",
        color_continuous_scale=[palette["bar_soft"], palette["bar"]],
        text_auto=".2f",
    )
    figure.update_coloraxes(showscale=False)
    figure.update_traces(textfont_color=palette["text"])
    return _apply_layout(figure, title)


def plot_confusion_matrix(matrix: list[list[int]], title: str) -> go.Figure:
    palette = _theme_palette()
    labels = ["Нет риска", "Есть риск"]
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale="Oranges",
            text=matrix,
            texttemplate="%{text}",
            textfont={"color": palette["text"]},
            hovertemplate="Предсказано: %{x}<br>Факт: %{y}<br>Количество: %{z}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Предсказание")
    figure.update_yaxes(title="Фактический класс")
    return _apply_layout(figure, title)


def plot_student_radar(student_row: pd.Series) -> go.Figure:
    palette = _theme_palette()
    categories = [
        "Посещаемость",
        "Платформа",
        "Вовлечённость",
        "Тесты",
        "Сон",
        "Средний балл",
    ]
    values = [
        float(student_row.get("attendance_rate", 0)),
        float(student_row.get("lms_activity", 0)),
        float(student_row.get("engagement_score", 0)),
        float(student_row.get("test_results", 0)),
        float(student_row.get("sleep_score", 0)),
        float(student_row.get("average_grade", 0)) * 20,
    ]
    figure = go.Figure()
    figure.add_trace(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Профиль студента",
            line=dict(color=palette["accent"], width=3),
            fillcolor=palette["accent_fill"],
        )
    )
    figure.update_polars(
        radialaxis=dict(
            visible=True,
            range=[0, 100],
            gridcolor=palette["grid"],
            linecolor=palette["grid"],
            tickfont=dict(color=palette["text"]),
        ),
        angularaxis=dict(tickfont=dict(color=palette["text"])),
    )
    return _apply_layout(figure, "Профиль студента по ключевым метрикам")


def plot_risk_component_breakdown(student_row: pd.Series) -> go.Figure:
    palette = _theme_palette()
    components = pd.Series(
        {
            COMPONENT_LABELS[column]: float(student_row.get(column, 0))
            for column in COMPONENT_LABELS
            if column in student_row
        }
    )
    contextual_delta = float(student_row.get("contextual_risk_delta", 0))
    if contextual_delta > 0:
        components["Контекстные сигналы"] = contextual_delta
    components = components.sort_values(ascending=False)
    figure = px.bar(
        x=components.index,
        y=components.values,
        color=components.values,
        color_continuous_scale=[palette["bar_soft"], palette["bar"]],
        text_auto=".1f",
    )
    figure.update_coloraxes(showscale=False)
    figure.update_traces(textfont_color=palette["text"])
    figure.update_xaxes(title="Компонент риска", tickangle=-18)
    figure.update_yaxes(title="Вклад в итоговый риск")
    return _apply_layout(figure, "Из чего складывается итоговый риск")


def plot_probability_gauge(probability: float, title: str, color: str) -> go.Figure:
    palette = _theme_palette()
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(probability) * 100,
            number={"suffix": "%", "font": {"color": palette["text"]}},
            title={"text": title, "font": {"color": palette["text"]}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": palette["text"],
                    "tickfont": {"color": palette["text"]},
                },
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 35], "color": palette["gauge_low"]},
                    {"range": [35, 65], "color": palette["gauge_mid"]},
                    {"range": [65, 100], "color": palette["gauge_high"]},
                ],
            },
        )
    )
    return _apply_layout(figure, title)


def plot_student_weekly_wellbeing(checkins_df: pd.DataFrame) -> go.Figure:
    if checkins_df.empty:
        return _apply_layout(go.Figure(), "Недельная динамика самочувствия")

    chart_df = checkins_df.sort_values("created_at").copy()
    chart_df["created_at"] = pd.to_datetime(chart_df["created_at"], errors="coerce")
    chart_df["point_label"] = chart_df["created_at"].dt.strftime("%d.%m %H:%M:%S")
    chart_df["point_label"] = chart_df["point_label"].fillna(chart_df["week_label"])
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=chart_df["point_label"],
            y=chart_df["energy_level"],
            mode="lines+markers",
            name="Энергия",
            line=dict(color="#2e8b57", width=3),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=chart_df["point_label"],
            y=chart_df["stress_level"],
            mode="lines+markers",
            name="Стресс",
            line=dict(color="#a61c1c", width=3),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=chart_df["point_label"],
            y=chart_df["mood_level"],
            mode="lines+markers",
            name="Настроение",
            line=dict(color="#c2891f", width=3),
        )
    )
    figure.update_yaxes(title="Уровень от 1 до 5", range=[1, 5])
    figure.update_xaxes(title="Дата и время отметки", tickangle=-20)
    return _apply_layout(figure, "Недельная динамика самочувствия")


def plot_student_vs_group(student_row: pd.Series, group_df: pd.DataFrame) -> go.Figure:
    palette = _theme_palette()
    group_mean = group_df[["attendance_rate", "lms_activity", "engagement_score", "average_grade"]].mean()
    comparison = pd.DataFrame(
        {
            "Показатель": ["Посещаемость", "Активность на платформе", "Вовлечённость", "Средний балл x20"],
            "Студент": [
                float(student_row["attendance_rate"]),
                float(student_row["lms_activity"]),
                float(student_row["engagement_score"]),
                float(student_row["average_grade"]) * 20,
            ],
            "Среднее по группе": [
                float(group_mean["attendance_rate"]),
                float(group_mean["lms_activity"]),
                float(group_mean["engagement_score"]),
                float(group_mean["average_grade"]) * 20,
            ],
        }
    )
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=comparison["Показатель"],
            y=comparison["Студент"],
            name="Студент",
            marker_color=palette["accent"],
        )
    )
    figure.add_trace(
        go.Bar(
            x=comparison["Показатель"],
            y=comparison["Среднее по группе"],
            name="Среднее по группе",
            marker_color=palette["group"],
        )
    )
    figure.update_layout(barmode="group")
    figure.update_yaxes(title="Значение")
    return _apply_layout(figure, "Сравнение со своей группой")
