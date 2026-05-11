from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_generator import REQUIRED_COLUMNS, enrich_student_dataset, generate_synthetic_students, save_synthetic_dataset

TARGET_COLUMNS = ["dropout_risk_label", "burnout_risk_label", "fail_subject_label"]
FEATURE_COLUMNS = [column for column in REQUIRED_COLUMNS if column not in {"student_id", *TARGET_COLUMNS}]

DISPLAY_LABELS = {
    "student_id": "ID студента",
    "age": "Возраст",
    "course": "Курс",
    "average_grade": "Средний балл",
    "attendance_rate": "Посещаемость",
    "missed_deadlines": "Пропущенные дедлайны",
    "lms_activity": "Активность на платформе",
    "assignments_submitted": "Сданные задания",
    "assignments_missed": "Несданные задания",
    "average_lms_login_hour": "Среднее время входа на платформу",
    "inactive_days": "Дней без активности",
    "test_results": "Результаты тестов",
    "discussion_participation": "Участие в обсуждениях",
    "subject_load": "Нагрузка по предметам",
    "sleep_score": "Качество сна",
    "stress_score": "Уровень стресса",
    "engagement_score": "Вовлечённость",
    "dropout_probability": "Риск отчисления",
    "burnout_probability": "Риск выгорания",
    "fail_subject_probability": "Риск провала дисциплины",
    "ai_risk_score": "Индекс риска",
}


def clean_student_data(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    return enrich_student_dataset(df, random_state=random_state).sort_values("student_id").reset_index(drop=True)


def create_or_load_dataset(path: str | Path, num_students: int = 500, random_state: int = 42) -> pd.DataFrame:
    data_path = Path(path)
    if data_path.exists():
        return clean_student_data(pd.read_csv(data_path), random_state=random_state)

    dataset = generate_synthetic_students(num_students=num_students, random_state=random_state)
    save_synthetic_dataset(data_path, dataset)
    return dataset
