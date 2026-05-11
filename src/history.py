from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _seed_from_student(student_id: str) -> int:
    digest = hashlib.md5(student_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _bounded_series(current_value: float, start_value: float, periods: int, noise: np.ndarray, lower: float, upper: float) -> np.ndarray:
    trend = np.linspace(start_value, current_value, periods)
    return np.clip(trend + noise, lower, upper)


def build_student_history(student_row: pd.Series, periods: int = 6) -> pd.DataFrame:
    seed = _seed_from_student(str(student_row["student_id"]))
    rng = np.random.default_rng(seed)

    labels = [f"Неделя {index}" for index in range(periods - 5, periods + 1)]

    attendance = _bounded_series(
        float(student_row["attendance_rate"]),
        float(student_row["attendance_rate"]) - rng.uniform(3, 12),
        periods,
        rng.normal(0, 2.2, periods),
        30,
        100,
    )
    lms_activity = _bounded_series(
        float(student_row["lms_activity"]),
        float(student_row["lms_activity"]) - rng.uniform(5, 16),
        periods,
        rng.normal(0, 3.5, periods),
        5,
        100,
    )
    engagement = _bounded_series(
        float(student_row["engagement_score"]),
        float(student_row["engagement_score"]) - rng.uniform(4, 18),
        periods,
        rng.normal(0, 3.0, periods),
        5,
        100,
    )
    average_grade = _bounded_series(
        float(student_row["average_grade"]),
        float(student_row["average_grade"]) - rng.uniform(0.05, 0.5),
        periods,
        rng.normal(0, 0.08, periods),
        2.0,
        5.0,
    )

    return pd.DataFrame(
        {
            "period": labels,
            "attendance_rate": np.round(attendance, 1),
            "lms_activity": np.round(lms_activity, 1),
            "engagement_score": np.round(engagement, 1),
            "average_grade": np.round(average_grade, 2),
        }
    )
