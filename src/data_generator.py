from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "student_id",
    "age",
    "course",
    "average_grade",
    "attendance_rate",
    "missed_deadlines",
    "lms_activity",
    "assignments_submitted",
    "assignments_missed",
    "average_lms_login_hour",
    "inactive_days",
    "test_results",
    "discussion_participation",
    "subject_load",
    "sleep_score",
    "stress_score",
    "engagement_score",
    "dropout_risk_label",
    "burnout_risk_label",
    "fail_subject_label",
]

NUMERIC_COLUMNS = [column for column in REQUIRED_COLUMNS if column != "student_id"]

COLUMN_BOUNDS = {
    "age": (17, 30),
    "course": (1, 6),
    "average_grade": (2.0, 5.0),
    "attendance_rate": (30.0, 100.0),
    "missed_deadlines": (0, 12),
    "lms_activity": (5.0, 100.0),
    "assignments_submitted": (0, 18),
    "assignments_missed": (0, 10),
    "average_lms_login_hour": (6.0, 23.0),
    "inactive_days": (0, 30),
    "test_results": (20.0, 100.0),
    "discussion_participation": (0, 25),
    "subject_load": (20.0, 100.0),
    "sleep_score": (10.0, 100.0),
    "stress_score": (10.0, 100.0),
    "engagement_score": (5.0, 100.0),
    "dropout_risk_label": (0, 1),
    "burnout_risk_label": (0, 1),
    "fail_subject_label": (0, 1),
}

INTEGER_COLUMNS = {
    "age",
    "course",
    "missed_deadlines",
    "assignments_submitted",
    "assignments_missed",
    "inactive_days",
    "discussion_participation",
    "dropout_risk_label",
    "burnout_risk_label",
    "fail_subject_label",
}


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _clip(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.clip(values, lower, upper)


def infer_labels_from_features(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    working_df = df.copy()

    dropout_signal = (
        0.30 * ((5.0 - working_df["average_grade"]) / 3.0)
        + 0.18 * ((100 - working_df["attendance_rate"]) / 100)
        + 0.12 * (working_df["missed_deadlines"] / 12)
        + 0.12 * ((100 - working_df["lms_activity"]) / 100)
        + 0.10 * (working_df["inactive_days"] / 30)
        + 0.10 * ((100 - working_df["engagement_score"]) / 100)
        + 0.08 * (working_df["stress_score"] / 100)
    )
    burnout_signal = (
        0.28 * (working_df["stress_score"] / 100)
        + 0.18 * ((100 - working_df["sleep_score"]) / 100)
        + 0.16 * (working_df["subject_load"] / 100)
        + 0.12 * (working_df["missed_deadlines"] / 12)
        + 0.12 * ((100 - working_df["engagement_score"]) / 100)
        + 0.14 * (working_df["inactive_days"] / 30)
    )
    fail_signal = (
        0.28 * ((5.0 - working_df["average_grade"]) / 3.0)
        + 0.22 * ((100 - working_df["test_results"]) / 100)
        + 0.18 * (working_df["assignments_missed"] / 10)
        + 0.12 * (working_df["missed_deadlines"] / 12)
        + 0.10 * ((100 - working_df["attendance_rate"]) / 100)
        + 0.10 * ((100 - working_df["lms_activity"]) / 100)
    )

    dropout_probability = _sigmoid((dropout_signal - 0.42) * 7 + rng.normal(0, 0.24, len(df)))
    burnout_probability = _sigmoid((burnout_signal - 0.44) * 7 + rng.normal(0, 0.24, len(df)))
    fail_probability = _sigmoid((fail_signal - 0.40) * 7 + rng.normal(0, 0.24, len(df)))

    working_df["dropout_risk_label"] = rng.binomial(1, dropout_probability)
    working_df["burnout_risk_label"] = rng.binomial(1, burnout_probability)
    working_df["fail_subject_label"] = rng.binomial(1, fail_probability)
    return working_df


def generate_synthetic_students(num_students: int = 500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    num_students = max(int(num_students), 50)

    course = rng.choice([1, 2, 3, 4], size=num_students, p=[0.28, 0.29, 0.24, 0.19])
    age = _clip(np.round(16 + course + rng.normal(2.1, 1.3, num_students)), 17, 29).astype(int)
    subject_load = _clip(45 + course * 8 + rng.normal(0, 12, num_students), 25, 100)
    stress_score = _clip(30 + 0.38 * subject_load + rng.normal(0, 11, num_students), 10, 100)
    sleep_score = _clip(86 - 0.34 * stress_score + rng.normal(0, 10, num_students), 15, 100)
    attendance_rate = _clip(90 - 0.18 * stress_score + 0.10 * sleep_score + rng.normal(0, 8, num_students), 35, 100)
    lms_activity = _clip(78 - 0.20 * stress_score + 0.18 * sleep_score + rng.normal(0, 13, num_students), 10, 100)
    inactive_days = _clip(np.round(13 - (lms_activity / 9) + rng.normal(0, 2.6, num_students)), 0, 24).astype(int)
    missed_deadlines = _clip(
        np.round(0.6 + stress_score / 22 + inactive_days / 6 - lms_activity / 38 + rng.normal(0, 1.2, num_students)),
        0,
        12,
    ).astype(int)
    assignments_submitted = _clip(np.round(15 - missed_deadlines + rng.normal(0, 1.8, num_students)), 3, 18).astype(int)
    assignments_missed = _clip(np.round(17 - assignments_submitted + rng.normal(0, 1.1, num_students)), 0, 10).astype(int)
    discussion_participation = _clip(np.round(lms_activity / 8 + rng.normal(0, 2.0, num_students)), 0, 25).astype(int)
    test_results = _clip(
        36 + 0.22 * attendance_rate + 0.24 * lms_activity - 0.20 * stress_score + rng.normal(0, 10, num_students),
        20,
        100,
    )
    average_grade = _clip(
        1.8
        + 0.013 * attendance_rate
        + 0.016 * test_results
        - 0.010 * stress_score
        - 0.045 * missed_deadlines
        + rng.normal(0, 0.28, num_students),
        2.0,
        5.0,
    )
    engagement_score = _clip(
        0.28 * attendance_rate
        + 0.28 * lms_activity
        + 0.12 * test_results
        + 1.8 * discussion_participation
        - 1.8 * inactive_days
        + rng.normal(0, 8, num_students),
        5,
        100,
    )
    average_lms_login_hour = _clip(
        8.0 + rng.normal(4.8, 2.3, num_students) + inactive_days * 0.10 - (engagement_score / 100) * 1.5,
        6.0,
        23.0,
    )

    students = pd.DataFrame(
        {
            "student_id": [f"STU-{2026}-{index:04d}" for index in range(1, num_students + 1)],
            "age": age,
            "course": course.astype(int),
            "average_grade": np.round(average_grade, 2),
            "attendance_rate": np.round(attendance_rate, 1),
            "missed_deadlines": missed_deadlines,
            "lms_activity": np.round(lms_activity, 1),
            "assignments_submitted": assignments_submitted,
            "assignments_missed": assignments_missed,
            "average_lms_login_hour": np.round(average_lms_login_hour, 1),
            "inactive_days": inactive_days,
            "test_results": np.round(test_results, 1),
            "discussion_participation": discussion_participation,
            "subject_load": np.round(subject_load, 1),
            "sleep_score": np.round(sleep_score, 1),
            "stress_score": np.round(stress_score, 1),
            "engagement_score": np.round(engagement_score, 1),
        }
    )

    students = infer_labels_from_features(students, random_state=random_state)
    return students[REQUIRED_COLUMNS]


def enrich_student_dataset(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    working_df = df.copy()
    template_df = generate_synthetic_students(len(working_df) if len(working_df) else 500, random_state=random_state)

    working_df.columns = [column.strip().lower() for column in working_df.columns]

    for column in REQUIRED_COLUMNS:
        if column not in working_df.columns:
            working_df[column] = template_df[column].values

    for column in NUMERIC_COLUMNS:
        working_df[column] = pd.to_numeric(working_df[column], errors="coerce")
        if working_df[column].isna().all():
            working_df[column] = template_df[column].values
        else:
            working_df[column] = working_df[column].fillna(working_df[column].median())

        lower, upper = COLUMN_BOUNDS[column]
        working_df[column] = working_df[column].clip(lower=lower, upper=upper)
        if column in INTEGER_COLUMNS:
            working_df[column] = working_df[column].round().astype(int)
        else:
            working_df[column] = working_df[column].round(2)

    working_df["student_id"] = working_df["student_id"].fillna(template_df["student_id"])
    working_df["student_id"] = working_df["student_id"].astype(str)

    if {"dropout_risk_label", "burnout_risk_label", "fail_subject_label"} - set(df.columns.str.lower()):
        working_df = infer_labels_from_features(working_df, random_state=random_state)

    return working_df[REQUIRED_COLUMNS]


def save_synthetic_dataset(path: str | Path, df: pd.DataFrame | None = None, num_students: int = 500, random_state: int = 42) -> Path:
    dataset = df if df is not None else generate_synthetic_students(num_students=num_students, random_state=random_state)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    return output_path
