from __future__ import annotations

import pandas as pd


def generate_recommendations(student: pd.Series, top_factors: list[dict] | None = None) -> list[str]:
    recommendations: list[str] = []

    if student["attendance_rate"] < 75:
        recommendations.append("Стабилизировать посещаемость: договориться с преподавателем о коротком плане восстановления учебного ритма.")
    if student["missed_deadlines"] >= 4:
        recommendations.append("Разбить ближайшие дедлайны на маленькие задачи и проверять их ежедневно.")
    if student["lms_activity"] < 55 or student["inactive_days"] >= 7:
        recommendations.append("Вернуть регулярную активность в системе: заходить ежедневно и закрывать хотя бы одну учебную задачу.")
    if student["stress_score"] > 72 or student["burnout_probability"] > 0.6:
        recommendations.append("Снизить перегрузку на ближайшую неделю и обсудить с преподавателем признаки выгорания.")
    if student["subject_load"] > 78 or student["sleep_score"] < 45:
        recommendations.append("Пересобрать режим недели: сначала сон и самые обязательные учебные задачи, затем второстепенные.")
    if student["test_results"] < 65 or student["fail_subject_probability"] > 0.55:
        recommendations.append("Запросить пояснение по сложной теме и назначить точечную учебную консультацию.")
    if student["dropout_probability"] > 0.65 or student["ai_risk_score"] >= 75:
        recommendations.append("Составить персональный антикризисный план на 7 дней вместе с преподавателем.")
    if student["average_grade"] < 3.2:
        recommendations.append("Сконцентрироваться на одном самом слабом предмете и отработать его в первую очередь.")

    if top_factors:
        factor_names = {factor["feature"] for factor in top_factors}
        if "discussion_participation" in factor_names and student["discussion_participation"] < 5:
            recommendations.append("Чаще задавать вопросы и включаться в обсуждения, чтобы не выпадать из учебного контекста.")

    if not recommendations:
        recommendations.append("Сохранять текущий ритм и отмечать самочувствие хотя бы раз в неделю.")

    unique_recommendations: list[str] = []
    seen = set()
    for recommendation in recommendations:
        if recommendation not in seen:
            unique_recommendations.append(recommendation)
            seen.add(recommendation)
    return unique_recommendations[:6]
