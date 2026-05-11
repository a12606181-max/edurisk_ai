from __future__ import annotations

import pandas as pd

from src.preprocessing import FEATURE_COLUMNS

TARGET_WEIGHTS = {
    "dropout_risk_label": 0.42,
    "burnout_risk_label": 0.33,
    "fail_subject_label": 0.25,
}

RISK_DIRECTIONS = {
    "age": 0.15,
    "course": 0.08,
    "average_grade": -1.0,
    "attendance_rate": -1.0,
    "missed_deadlines": 1.0,
    "lms_activity": -1.0,
    "assignments_submitted": -0.8,
    "assignments_missed": 1.0,
    "average_lms_login_hour": 0.35,
    "inactive_days": 1.0,
    "test_results": -1.0,
    "discussion_participation": -0.7,
    "subject_load": 0.8,
    "sleep_score": -0.9,
    "stress_score": 1.0,
    "engagement_score": -1.0,
}

DISPLAY_NAMES = {
    "age": "Возраст",
    "course": "Курс",
    "average_grade": "Средний балл",
    "attendance_rate": "Посещаемость",
    "missed_deadlines": "Пропущенные дедлайны",
    "lms_activity": "Активность в системе",
    "assignments_submitted": "Сданные задания",
    "assignments_missed": "Несданные задания",
    "average_lms_login_hour": "Время входа в систему",
    "inactive_days": "Дней без активности",
    "test_results": "Результаты тестов",
    "discussion_participation": "Участие в обсуждениях",
    "subject_load": "Учебная нагрузка",
    "sleep_score": "Режим сна",
    "stress_score": "Стресс",
    "engagement_score": "Вовлечённость",
}


def top_global_features(bundle: dict, top_n: int = 10) -> pd.Series:
    combined = pd.Series(0.0, index=FEATURE_COLUMNS)
    for target, weight in TARGET_WEIGHTS.items():
        importance = pd.Series(bundle["models_by_target"][target]["feature_importance"]).reindex(FEATURE_COLUMNS).fillna(0)
        combined = combined.add(importance * weight, fill_value=0)

    total = float(combined.sum())
    if total > 0:
        combined = combined / total
    return combined.sort_values(ascending=False).head(top_n)


def _build_reason(feature: str, student_value: float, benchmark: float) -> str:
    label = DISPLAY_NAMES.get(feature, feature.replace("_", " "))
    if student_value > benchmark:
        return f"{label} выше среднего значения ({student_value:.1f} против {benchmark:.1f})."
    return f"{label} ниже среднего значения ({student_value:.1f} против {benchmark:.1f})."


def explain_student_risk(student: pd.Series, bundle: dict) -> dict:
    feature_means = bundle["feature_statistics"]["mean"]
    feature_stds = bundle["feature_statistics"]["std"]
    global_importance = top_global_features(bundle, top_n=len(FEATURE_COLUMNS))

    top_factors: list[dict] = []
    protective_factors: list[dict] = []

    for feature, importance in global_importance.items():
        student_value = float(student[feature])
        benchmark = float(feature_means.get(feature, 0))
        std = float(feature_stds.get(feature, 1) or 1)
        direction = float(RISK_DIRECTIONS.get(feature, 0))
        signed_deviation = ((student_value - benchmark) / std) * direction
        weighted_impact = signed_deviation * float(importance)

        payload = {
            "feature": feature,
            "label": DISPLAY_NAMES.get(feature, feature.replace("_", " ")),
            "student_value": round(student_value, 2),
            "benchmark": round(benchmark, 2),
            "impact_score": round(abs(weighted_impact) * 100, 2),
            "reason": _build_reason(feature, student_value, benchmark),
        }

        if weighted_impact > 0:
            top_factors.append(payload)
        elif weighted_impact < 0:
            protective_factors.append(payload)

    top_factors = sorted(top_factors, key=lambda item: item["impact_score"], reverse=True)[:5]
    protective_factors = sorted(protective_factors, key=lambda item: item["impact_score"], reverse=True)[:3]

    dominant_risk = max(
        [
            ("риск отчисления", float(student["dropout_probability"])),
            ("риск выгорания", float(student["burnout_probability"])),
            ("риск академических проблем", float(student["fail_subject_probability"])),
        ],
        key=lambda item: item[1],
    )[0]

    main_drivers = ", ".join(factor["label"].lower() for factor in top_factors[:3]) if top_factors else "комбинация поведенческих факторов"
    narrative = (
        f"Базовая модель относит студента к зоне, где сильнее всего выражен {dominant_risk}. "
        f"На итоговую оценку больше всего влияют: {main_drivers}. "
        "Система сравнивает профиль студента со средними значениями по выборке и отмечает признаки, которые сильнее всего двигают риск вверх."
    )

    return {
        "top_factors": top_factors,
        "protective_factors": protective_factors,
        "narrative": narrative,
        "global_importance": global_importance.head(10).to_dict(),
    }
