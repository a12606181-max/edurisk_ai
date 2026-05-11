from __future__ import annotations

import numpy as np
import pandas as pd

RISK_ORDER = ["Низкий риск", "Умеренный риск", "Высокий риск", "Критический риск"]


def _normalize(series: pd.Series, lower: float, upper: float, invert: bool = False) -> pd.Series:
    normalized = (series - lower) / (upper - lower)
    normalized = normalized.clip(lower=0, upper=1)
    return 1 - normalized if invert else normalized


def assign_risk_group(score: float) -> str:
    if score < 35:
        return "Низкий риск"
    if score < 55:
        return "Умеренный риск"
    if score < 75:
        return "Высокий риск"
    return "Критический риск"


def assign_intervention_priority(score: float, dropout_probability: float, burnout_probability: float) -> str:
    if score >= 75 or dropout_probability >= 0.80:
        return "Срочно"
    if score >= 60 or burnout_probability >= 0.68 or dropout_probability >= 0.65:
        return "В течение недели"
    if score >= 40:
        return "Планово"
    return "Наблюдение"


def priority_to_sla(priority: str) -> int:
    mapping = {
        "Срочно": 2,
        "В течение недели": 7,
        "Планово": 14,
        "Наблюдение": 30,
    }
    return mapping.get(priority, 14)


def calculate_ai_risk_scores(df: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    merged_df = df.merge(predictions, on="student_id", how="left")

    attendance_risk = _normalize(merged_df["attendance_rate"], 35, 100, invert=True)
    gpa_risk = _normalize(merged_df["average_grade"], 2.0, 5.0, invert=True)
    lms_risk = _normalize(merged_df["lms_activity"], 10, 100, invert=True)
    deadlines_risk = _normalize(merged_df["missed_deadlines"], 0, 12)
    inactivity_risk = _normalize(merged_df["inactive_days"], 0, 30)
    engagement_base_risk = _normalize(merged_df["engagement_score"], 5, 100, invert=True)
    discussion_risk = _normalize(merged_df["discussion_participation"], 0, 25, invert=True)

    merged_df["component_dropout"] = 100 * 0.34 * merged_df["dropout_probability"]
    merged_df["component_burnout"] = 100 * 0.24 * merged_df["burnout_probability"]
    merged_df["component_fail_subject"] = 100 * 0.18 * merged_df["fail_subject_probability"]
    merged_df["component_attendance"] = 100 * 0.08 * attendance_risk
    merged_df["component_gpa"] = 100 * 0.06 * gpa_risk
    merged_df["component_lms"] = 100 * 0.04 * lms_risk
    merged_df["component_deadlines"] = 100 * 0.03 * deadlines_risk
    merged_df["component_inactivity"] = 100 * 0.03 * inactivity_risk

    score = (
        merged_df["component_dropout"]
        + merged_df["component_burnout"]
        + merged_df["component_fail_subject"]
        + merged_df["component_attendance"]
        + merged_df["component_gpa"]
        + merged_df["component_lms"]
        + merged_df["component_deadlines"]
        + merged_df["component_inactivity"]
    )

    engagement_signal = 150 * (
        0.35 * lms_risk
        + 0.25 * inactivity_risk
        + 0.20 * engagement_base_risk
        + 0.10 * discussion_risk
        + 0.10 * attendance_risk
    )

    merged_df["ai_risk_score"] = np.round(score.clip(0, 100), 1)
    merged_df["ai_risk_group"] = merged_df["ai_risk_score"].apply(assign_risk_group)
    merged_df["engagement_risk_score"] = np.round(engagement_signal.clip(0, 100), 1)
    merged_df["engagement_risk_group"] = merged_df["engagement_risk_score"].apply(assign_risk_group)
    merged_df["intervention_priority"] = merged_df.apply(
        lambda row: assign_intervention_priority(
            float(row["ai_risk_score"]),
            float(row["dropout_probability"]),
            float(row["burnout_probability"]),
        ),
        axis=1,
    )
    merged_df["support_urgency_days"] = merged_df["intervention_priority"].apply(priority_to_sla)
    return merged_df
