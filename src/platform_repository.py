from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from auth.security import hash_password, normalize_email, verify_password
from src.data_generator import REQUIRED_COLUMNS, generate_synthetic_students, save_synthetic_dataset
from src.explainability import explain_student_risk
from src.model_training import load_model_bundle, predict_target_probabilities, save_model_bundle, train_all_models
from src.preprocessing import clean_student_data
from src.recommendations import generate_recommendations
from src.risk_scoring import assign_intervention_priority, assign_risk_group, calculate_ai_risk_scores, priority_to_sla
from src.student_tests import TEST_DEFINITIONS, assessment_delta_from_row, calculate_test_result

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "database" / "edurisk.db"
DATA_PATH = BASE_DIR / "data" / "synthetic_students.csv"
MODEL_PATH = BASE_DIR / "models" / "trained_model.pkl"

DEFAULT_INSTITUTION = "Колледж цифровых технологий"
DEFAULT_GROUPS = ["ИС-21", "ПИ-22", "ПО-23", "ДА-24", "СА-25"]
DEFAULT_TEACHER_PASSWORD = "Teacher123!"
DEFAULT_STUDENT_PASSWORD = "Student123!"

TEACHER_PROFILES = [
    ("TCH-001", "Анна Волкова", "Информационные системы", "Аналитика данных, Python", DEFAULT_INSTITUTION, "ИС-21"),
    ("TCH-002", "Илья Смирнов", "Программная инженерия", "Алгоритмы, веб-разработка", DEFAULT_INSTITUTION, "ПИ-22"),
    ("TCH-003", "Марина Белова", "Разработка ПО", "Базы данных, тестирование", DEFAULT_INSTITUTION, "ПО-23"),
    ("TCH-004", "Сергей Крылов", "Цифровая аналитика", "Статистика, визуализация", DEFAULT_INSTITUTION, "ДА-24"),
    ("TCH-005", "Елена Орлова", "Системное администрирование", "Сети, инфраструктура", DEFAULT_INSTITUTION, "СА-25"),
]

DEMO_STUDENT_NAMES = [
    "Алина Сергеевна Морозова",
    "Илья Андреевич Соколов",
    "Мария Викторовна Лебедева",
    "Даниил Олегович Кузнецов",
    "Софья Павловна Волкова",
    "Кирилл Максимович Орлов",
    "Полина Алексеевна Романова",
    "Артём Игоревич Беляев",
    "Екатерина Дмитриевна Новикова",
    "Никита Романович Фёдоров",
    "Валерия Антоновна Павлова",
    "Тимофей Евгеньевич Громов",
    "Анастасия Ильинична Зайцева",
    "Максим Сергеевич Комаров",
    "Вероника Денисовна Титова",
    "Егор Константинович Жуков",
    "Дарья Алексеевна Крылова",
    "Лев Артёмович Виноградов",
    "Ксения Михайловна Ермакова",
    "Степан Рустамович Киселёв",
]

RISK_KEYWORDS = {
    "выгора": 5.0,
    "устал": 4.0,
    "трев": 4.0,
    "не успева": 4.0,
    "стресс": 4.0,
    "пропуск": 3.0,
    "сложно": 2.5,
    "тяжело": 3.0,
    "апат": 5.0,
    "не понимаю": 2.5,
}


def now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_platform(seed_students: int = 120, random_state: int = 42) -> dict:
    with get_connection() as connection:
        _create_tables(connection)
        if _table_count(connection, "users") == 0:
            _seed_demo_data(connection, seed_students=seed_students, random_state=random_state)
        _normalize_directory_data(connection)
        _seed_group_subjects(connection)
        _refresh_all_metrics_from_journals(connection)
        student_count = _table_count(connection, "students")
        prediction_count = _table_count(connection, "predictions")

    if MODEL_PATH.exists() and student_count > 0 and prediction_count == student_count:
        return load_model_bundle(MODEL_PATH)
    return refresh_predictions(random_state=random_state, retrain=not MODEL_PATH.exists())


def _create_tables(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL CHECK (role IN ('Admin', 'Teacher', 'Student')),
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS teachers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL UNIQUE,
            teacher_id TEXT NOT NULL UNIQUE,
            department TEXT NOT NULL,
            subjects TEXT NOT NULL,
            institution_name TEXT NOT NULL DEFAULT '',
            managed_group TEXT NOT NULL DEFAULT '',
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL UNIQUE,
            student_id TEXT NOT NULL UNIQUE,
            group_name TEXT NOT NULL,
            course INTEGER NOT NULL,
            institution_name TEXT NOT NULL DEFAULT '',
            assigned_teacher_id TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (assigned_teacher_id) REFERENCES teachers(teacher_id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS student_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL UNIQUE,
            age INTEGER NOT NULL,
            course INTEGER NOT NULL,
            average_grade REAL NOT NULL,
            attendance_rate REAL NOT NULL,
            missed_deadlines INTEGER NOT NULL,
            lms_activity REAL NOT NULL,
            assignments_submitted INTEGER NOT NULL,
            assignments_missed INTEGER NOT NULL,
            average_lms_login_hour REAL NOT NULL,
            inactive_days INTEGER NOT NULL,
            test_results REAL NOT NULL,
            discussion_participation INTEGER NOT NULL,
            subject_load REAL NOT NULL,
            sleep_score REAL NOT NULL,
            stress_score REAL NOT NULL,
            engagement_score REAL NOT NULL,
            dropout_risk_label INTEGER NOT NULL,
            burnout_risk_label INTEGER NOT NULL,
            fail_subject_label INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL UNIQUE,
            dropout_probability REAL NOT NULL,
            burnout_probability REAL NOT NULL,
            fail_subject_probability REAL NOT NULL,
            ai_risk_score REAL NOT NULL,
            ai_risk_group TEXT NOT NULL,
            engagement_risk_score REAL NOT NULL,
            engagement_risk_group TEXT NOT NULL,
            intervention_priority TEXT NOT NULL,
            support_urgency_days INTEGER NOT NULL,
            component_dropout REAL NOT NULL,
            component_burnout REAL NOT NULL,
            component_fail_subject REAL NOT NULL,
            component_attendance REAL NOT NULL,
            component_gpa REAL NOT NULL,
            component_lms REAL NOT NULL,
            component_deadlines REAL NOT NULL,
            component_inactivity REAL NOT NULL,
            explanation_summary TEXT,
            top_risk_factors TEXT,
            generated_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            recommendation_text TEXT NOT NULL,
            recommendation_rank INTEGER NOT NULL,
            priority TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            teacher_id TEXT,
            audience TEXT NOT NULL,
            severity TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS teacher_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            sender_role TEXT NOT NULL DEFAULT 'Teacher',
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS teacher_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            activity_score INTEGER NOT NULL,
            behavior_score INTEGER NOT NULL,
            concern_level INTEGER NOT NULL,
            observation_text TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS student_checkins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            week_label TEXT NOT NULL,
            energy_level INTEGER NOT NULL,
            stress_level INTEGER NOT NULL,
            mood_level INTEGER NOT NULL,
            workload_level INTEGER NOT NULL,
            burnout_test_score INTEGER NOT NULL,
            fatigue_test_score INTEGER NOT NULL,
            notes TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS assistant_conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            author_role TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS student_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            test_code TEXT NOT NULL,
            test_name TEXT NOT NULL,
            score INTEGER NOT NULL,
            max_score INTEGER NOT NULL,
            severity TEXT NOT NULL,
            answers_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS training_case_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            case_code TEXT NOT NULL,
            case_title TEXT NOT NULL,
            score INTEGER NOT NULL,
            max_score INTEGER NOT NULL,
            percent REAL NOT NULL,
            answers_json TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS custom_tests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            title TEXT NOT NULL,
            topic TEXT NOT NULL,
            description TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS custom_test_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            test_id INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            option_a TEXT NOT NULL,
            option_b TEXT NOT NULL,
            option_c TEXT NOT NULL,
            option_d TEXT NOT NULL,
            correct_option TEXT NOT NULL,
            explanation TEXT NOT NULL,
            sort_order INTEGER NOT NULL,
            FOREIGN KEY (test_id) REFERENCES custom_tests(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS custom_test_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            test_id INTEGER NOT NULL,
            student_id TEXT NOT NULL,
            score INTEGER NOT NULL,
            max_score INTEGER NOT NULL,
            percent REAL NOT NULL,
            answers_json TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (test_id) REFERENCES custom_tests(id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS learning_reflections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            module_slug TEXT NOT NULL,
            artifact_type TEXT NOT NULL DEFAULT 'reflection',
            title TEXT NOT NULL,
            reflection_text TEXT NOT NULL,
            action_plan TEXT NOT NULL DEFAULT '',
            success_criteria TEXT NOT NULL DEFAULT '',
            next_review_at TEXT,
            case_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS module_assessment_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            assessment_code TEXT NOT NULL,
            assessment_title TEXT NOT NULL,
            score INTEGER NOT NULL,
            max_score INTEGER NOT NULL,
            percent REAL NOT NULL,
            answers_json TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS intervention_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            teacher_id TEXT NOT NULL,
            title TEXT NOT NULL,
            risk_focus TEXT NOT NULL,
            action_steps TEXT NOT NULL,
            success_criteria TEXT NOT NULL,
            review_date TEXT,
            status TEXT NOT NULL DEFAULT 'planned',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS activity_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor_user_id INTEGER,
            actor_role TEXT,
            action_type TEXT NOT NULL,
            subject_type TEXT NOT NULL,
            subject_id TEXT,
            subject_label TEXT,
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY (actor_user_id) REFERENCES users(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS group_subjects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            group_name TEXT NOT NULL,
            subject_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (teacher_id, group_name, subject_name),
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS attendance_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            subject_id INTEGER NOT NULL,
            week_label TEXT NOT NULL,
            total_classes INTEGER NOT NULL,
            missed_classes INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (student_id, subject_id, week_label),
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES group_subjects(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS grade_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            subject_id INTEGER NOT NULL,
            grade_value REAL NOT NULL,
            grade_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES group_subjects(id) ON DELETE CASCADE
        );
        """
    )
    _ensure_column(connection, "teachers", "institution_name", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(connection, "teachers", "managed_group", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(connection, "students", "institution_name", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(connection, "teacher_messages", "sender_role", "TEXT NOT NULL DEFAULT 'Teacher'")


def _ensure_column(connection: sqlite3.Connection, table_name: str, column_name: str, definition: str) -> None:
    columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()}
    if column_name not in columns:
        connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}")


def _table_count(connection: sqlite3.Connection, table_name: str) -> int:
    result = connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
    return int(result[0]) if result else 0


def _log_activity(
    connection: sqlite3.Connection,
    actor_user_id: int | None,
    action_type: str,
    subject_type: str,
    subject_id: Any = None,
    subject_label: str = "",
    details: dict[str, Any] | None = None,
) -> None:
    actor_role = None
    if actor_user_id is not None:
        actor_row = connection.execute(
            "SELECT role FROM users WHERE id = ?",
            (int(actor_user_id),),
        ).fetchone()
        actor_role = actor_row["role"] if actor_row else None

    connection.execute(
        """
        INSERT INTO activity_log (
            actor_user_id, actor_role, action_type, subject_type,
            subject_id, subject_label, details_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(actor_user_id) if actor_user_id is not None else None,
            actor_role,
            action_type.strip(),
            subject_type.strip(),
            None if subject_id is None else str(subject_id),
            subject_label.strip(),
            json.dumps(details or {}, ensure_ascii=False),
            now_iso(),
        ),
    )


def _create_user(connection: sqlite3.Connection, role: str, email: str, password: str, full_name: str) -> int:
    cursor = connection.execute(
        """
        INSERT INTO users (role, email, password_hash, full_name, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (role, normalize_email(email), hash_password(password), full_name, now_iso()),
    )
    return int(cursor.lastrowid)


def _seed_demo_data(connection: sqlite3.Connection, seed_students: int = 120, random_state: int = 42) -> None:
    _create_user(connection, "Admin", "admin@edurisk.ai", "Admin123!", "Системный администратор EduRisk")

    teacher_ids: list[str] = []
    for index, (teacher_id, full_name, department, subjects, institution_name, managed_group) in enumerate(TEACHER_PROFILES, start=1):
        user_id = _create_user(connection, "Teacher", f"teacher{index}@edurisk.ai", DEFAULT_TEACHER_PASSWORD, full_name)
        connection.execute(
            """
            INSERT INTO teachers (user_id, teacher_id, department, subjects, institution_name, managed_group)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, teacher_id, department, subjects, institution_name, managed_group),
        )
        teacher_ids.append(teacher_id)

    metrics_df = generate_synthetic_students(seed_students, random_state=random_state)
    for index, metric_row in metrics_df.reset_index(drop=True).iterrows():
        teacher_profile = TEACHER_PROFILES[index % len(TEACHER_PROFILES)]
        teacher_id = teacher_profile[0]
        institution_name = teacher_profile[4]
        group_name = teacher_profile[5]
        full_name = DEMO_STUDENT_NAMES[index % len(DEMO_STUDENT_NAMES)]
        email = f"student{index + 1:03d}@edurisk.ai"
        course = int(metric_row["course"])
        student_id = str(metric_row["student_id"])

        user_id = _create_user(connection, "Student", email, DEFAULT_STUDENT_PASSWORD, full_name)
        connection.execute(
            """
            INSERT INTO students (user_id, student_id, group_name, course, institution_name, assigned_teacher_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, student_id, group_name, course, institution_name, teacher_id),
        )
        _insert_metric_row(connection, metric_row.to_dict() | {"student_id": student_id, "course": course})

    connection.commit()


def _normalize_directory_data(connection: sqlite3.Connection) -> None:
    connection.execute(
        "UPDATE users SET full_name = ? WHERE email = ?",
        ("Системный администратор EduRisk", "admin@edurisk.ai"),
    )
    connection.execute(
        "UPDATE teachers SET institution_name = ? WHERE institution_name IS NULL OR TRIM(institution_name) = ''",
        (DEFAULT_INSTITUTION,),
    )
    for index, (_, full_name, department, subjects, _, managed_group) in enumerate(TEACHER_PROFILES, start=1):
        teacher_email = f"teacher{index}@edurisk.ai"
        connection.execute(
            "UPDATE users SET full_name = ? WHERE email = ?",
            (full_name, teacher_email),
        )
        connection.execute(
            """
            UPDATE teachers
            SET department = ?, subjects = ?
            WHERE user_id = (SELECT id FROM users WHERE email = ?)
            """,
            (department, subjects, teacher_email),
        )
        connection.execute(
            """
            UPDATE teachers
            SET managed_group = ?
            WHERE (managed_group IS NULL OR TRIM(managed_group) = '')
              AND user_id = (SELECT id FROM users WHERE email = ?)
            """,
            (managed_group, teacher_email),
        )

    connection.execute(
        "UPDATE students SET institution_name = ? WHERE institution_name IS NULL OR TRIM(institution_name) = ''",
        (DEFAULT_INSTITUTION,),
    )

    demo_students = connection.execute(
        """
        SELECT id, email
        FROM users
        WHERE role = 'Student' AND email LIKE 'student%@edurisk.ai'
        ORDER BY email
        """
    ).fetchall()
    for index, row in enumerate(demo_students):
        full_name = DEMO_STUDENT_NAMES[index % len(DEMO_STUDENT_NAMES)]
        connection.execute(
            "UPDATE users SET full_name = ? WHERE id = ?",
            (full_name, row["id"]),
        )

    connection.execute(
        """
        UPDATE students
        SET group_name = (
            SELECT managed_group
            FROM teachers
            WHERE teachers.teacher_id = students.assigned_teacher_id
        )
        WHERE assigned_teacher_id IS NOT NULL
          AND EXISTS (
            SELECT 1
            FROM teachers
            WHERE teachers.teacher_id = students.assigned_teacher_id
              AND teachers.managed_group IS NOT NULL
              AND TRIM(teachers.managed_group) <> ''
          )
        """
    )

    unmatched_students = connection.execute(
        """
        SELECT student_id, institution_name, group_name
        FROM students
        WHERE assigned_teacher_id IS NULL
        """
    ).fetchall()
    for row in unmatched_students:
        teacher_id = _find_matching_teacher(connection, row["institution_name"], row["group_name"])
        if teacher_id:
            connection.execute(
                "UPDATE students SET assigned_teacher_id = ? WHERE student_id = ?",
                (teacher_id, row["student_id"]),
            )
    connection.commit()


def _extract_subject_names(raw_subjects: str) -> list[str]:
    names = [item.strip() for item in str(raw_subjects or "").split(",") if item.strip()]
    if not names:
        return ["Учебный предмет"]
    return names


def _seed_group_subjects(connection: sqlite3.Connection) -> None:
    teacher_rows = connection.execute(
        """
        SELECT teacher_id, managed_group, subjects
        FROM teachers
        WHERE managed_group IS NOT NULL AND TRIM(managed_group) <> ''
        """
    ).fetchall()
    for row in teacher_rows:
        for subject_name in _extract_subject_names(row["subjects"]):
            connection.execute(
                """
                INSERT OR IGNORE INTO group_subjects (teacher_id, group_name, subject_name, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (row["teacher_id"], row["managed_group"], subject_name, now_iso()),
            )
    connection.commit()


def _refresh_all_metrics_from_journals(connection: sqlite3.Connection) -> None:
    student_ids = [
        row["student_id"]
        for row in connection.execute("SELECT student_id FROM students ORDER BY student_id").fetchall()
    ]
    for student_id in student_ids:
        _recalculate_student_metrics_from_records(connection, student_id)


def _recalculate_student_metrics_from_records(connection: sqlite3.Connection, student_id: str) -> None:
    metric_row = connection.execute(
        """
        SELECT average_grade, attendance_rate, test_results, subject_load, engagement_score
        FROM student_metrics
        WHERE student_id = ?
        """,
        (student_id,),
    ).fetchone()
    if metric_row is None:
        return

    attendance_row = connection.execute(
        """
        SELECT
            COALESCE(SUM(total_classes), 0) AS total_classes,
            COALESCE(SUM(missed_classes), 0) AS missed_classes,
            COUNT(*) AS attendance_entries,
            COUNT(DISTINCT subject_id) AS attendance_subjects
        FROM attendance_records
        WHERE student_id = ?
        """,
        (student_id,),
    ).fetchone()
    grade_row = connection.execute(
        """
        SELECT
            AVG(grade_value) AS average_grade,
            COUNT(*) AS grade_entries,
            COUNT(DISTINCT subject_id) AS grade_subjects
        FROM grade_records
        WHERE student_id = ?
        """,
        (student_id,),
    ).fetchone()

    total_classes = int(attendance_row["total_classes"] or 0)
    missed_classes = int(attendance_row["missed_classes"] or 0)
    attendance_entries = int(attendance_row["attendance_entries"] or 0)
    grade_entries = int(grade_row["grade_entries"] or 0)
    subject_count = max(
        int(attendance_row["attendance_subjects"] or 0),
        int(grade_row["grade_subjects"] or 0),
    )

    attendance_rate = float(metric_row["attendance_rate"])
    if total_classes > 0:
        attended_classes = max(0, total_classes - missed_classes)
        attendance_rate = round((attended_classes / total_classes) * 100, 1)

    average_grade = float(metric_row["average_grade"])
    if grade_entries > 0 and grade_row["average_grade"] is not None:
        average_grade = round(min(5.0, max(2.0, float(grade_row["average_grade"]))), 2)

    test_results = float(metric_row["test_results"])
    if grade_entries > 0:
        test_results = round(min(100.0, max(20.0, average_grade * 20)), 1)

    subject_load = float(metric_row["subject_load"])
    if subject_count > 0:
        subject_load = round(min(100.0, max(20.0, subject_count * 18.0)), 1)

    engagement_score = float(metric_row["engagement_score"])
    if attendance_entries > 0 or grade_entries > 0:
        grade_signal = average_grade * 20
        attendance_signal = attendance_rate
        stability_signal = max(0.0, 100.0 - missed_classes * 4.0)
        engagement_score = round(
            min(100.0, max(5.0, 0.45 * attendance_signal + 0.35 * grade_signal + 0.20 * stability_signal)),
            1,
        )

    connection.execute(
        """
        UPDATE student_metrics
        SET average_grade = ?,
            attendance_rate = ?,
            test_results = ?,
            subject_load = ?,
            engagement_score = ?,
            updated_at = ?
        WHERE student_id = ?
        """,
        (
            average_grade,
            attendance_rate,
            test_results,
            subject_load,
            engagement_score,
            now_iso(),
            student_id,
        ),
    )


def _insert_metric_row(connection: sqlite3.Connection, metric_row: dict[str, Any]) -> None:
    payload = [metric_row[column] for column in REQUIRED_COLUMNS]
    connection.execute(
        f"""
        INSERT OR REPLACE INTO student_metrics (
            {", ".join(REQUIRED_COLUMNS)},
            updated_at
        ) VALUES ({", ".join("?" for _ in REQUIRED_COLUMNS)}, ?)
        """,
        (*payload, now_iso()),
    )


def get_model_bundle() -> dict:
    if MODEL_PATH.exists():
        return load_model_bundle(MODEL_PATH)
    return refresh_predictions(retrain=True)


def sync_ai_pipeline(random_state: int = 42) -> dict:
    return refresh_predictions(random_state=random_state, retrain=True)


def refresh_predictions(random_state: int = 42, retrain: bool = False) -> dict:
    with get_connection() as connection:
        metrics_df = pd.read_sql_query(
            f"SELECT {', '.join(REQUIRED_COLUMNS)} FROM student_metrics ORDER BY student_id",
            connection,
        )
        if metrics_df.empty:
            raise RuntimeError("В базе нет метрик студентов для расчёта диагностики.")

        clean_df = clean_student_data(metrics_df, random_state=random_state)
        bundle = train_all_models(clean_df, random_state=random_state, model_path=MODEL_PATH) if retrain or not MODEL_PATH.exists() else load_model_bundle(MODEL_PATH)
        predictions_df = predict_target_probabilities(clean_df, bundle)
        scored_df = calculate_ai_risk_scores(clean_df, predictions_df)

        save_synthetic_dataset(DATA_PATH, clean_df)
        save_model_bundle(bundle, MODEL_PATH)

        connection.execute("DELETE FROM predictions")
        connection.execute("DELETE FROM recommendations")
        connection.execute("DELETE FROM alerts")

        directory_df = pd.read_sql_query(
            "SELECT student_id, group_name, institution_name, assigned_teacher_id FROM students ORDER BY student_id",
            connection,
        )
        scored_df = scored_df.merge(directory_df, on="student_id", how="left")

        for _, row in scored_df.iterrows():
            explanation = explain_student_risk(row, bundle)
            top_factors = ", ".join(factor["label"] for factor in explanation["top_factors"])
            connection.execute(
                """
                INSERT INTO predictions (
                    student_id, dropout_probability, burnout_probability, fail_subject_probability,
                    ai_risk_score, ai_risk_group, engagement_risk_score, engagement_risk_group,
                    intervention_priority, support_urgency_days,
                    component_dropout, component_burnout, component_fail_subject, component_attendance,
                    component_gpa, component_lms, component_deadlines, component_inactivity,
                    explanation_summary, top_risk_factors, generated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["student_id"],
                    row["dropout_probability"],
                    row["burnout_probability"],
                    row["fail_subject_probability"],
                    row["ai_risk_score"],
                    row["ai_risk_group"],
                    row["engagement_risk_score"],
                    row["engagement_risk_group"],
                    row["intervention_priority"],
                    row["support_urgency_days"],
                    row["component_dropout"],
                    row["component_burnout"],
                    row["component_fail_subject"],
                    row["component_attendance"],
                    row["component_gpa"],
                    row["component_lms"],
                    row["component_deadlines"],
                    row["component_inactivity"],
                    explanation["narrative"],
                    top_factors,
                    now_iso(),
                ),
            )

            for rank, recommendation in enumerate(generate_recommendations(row, explanation["top_factors"]), start=1):
                priority = "Срочно" if row["ai_risk_score"] >= 75 else "В работе" if row["ai_risk_score"] >= 55 else "Профилактика"
                connection.execute(
                    """
                    INSERT INTO recommendations (student_id, recommendation_text, recommendation_rank, priority, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (row["student_id"], recommendation, rank, priority, now_iso()),
                )

            for alert in _build_alerts(row):
                connection.execute(
                    """
                    INSERT INTO alerts (student_id, teacher_id, audience, severity, alert_type, message, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["student_id"],
                        row.get("assigned_teacher_id"),
                        alert["audience"],
                        alert["severity"],
                        alert["alert_type"],
                        alert["message"],
                        now_iso(),
                    ),
                )

        connection.commit()

    return bundle


def _build_alerts(student_row: pd.Series) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    student_id = str(student_row["student_id"])

    if float(student_row["ai_risk_score"]) >= 75:
        alerts.append(
            {
                "audience": "Teacher",
                "severity": "Критично",
                "alert_type": "Общий риск",
                "message": f"Студент {student_id} находится в критической зоне риска и требует быстрого контакта.",
            }
        )
        alerts.append(
            {
                "audience": "Student",
                "severity": "Важно",
                "alert_type": "Поддержка",
                "message": "Платформа рекомендует связаться с преподавателем и составить короткий план поддержки на ближайшую неделю.",
            }
        )

    if float(student_row["burnout_probability"]) >= 0.68:
        alerts.append(
            {
                "audience": "Teacher",
                "severity": "Важно",
                "alert_type": "Выгорание",
                "message": f"У студента {student_id} повышенный риск выгорания. Нужна проверка нагрузки и самочувствия.",
            }
        )

    if float(student_row["attendance_rate"]) < 60:
        alerts.append(
            {
                "audience": "Teacher",
                "severity": "Важно",
                "alert_type": "Посещаемость",
                "message": f"Посещаемость студента {student_id} опустилась ниже 60%.",
            }
        )

    return alerts


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, email, password_hash, role, full_name, is_active FROM users WHERE email = ?",
            (normalize_email(email),),
        ).fetchone()
        if row is None or int(row["is_active"]) != 1:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return get_user_context(int(row["id"]), connection=connection)


def get_user_context(user_id: int, connection: sqlite3.Connection | None = None) -> dict[str, Any]:
    owns_connection = connection is None
    connection = connection or get_connection()
    try:
        base_row = connection.execute(
            "SELECT id, role, full_name, email FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if base_row is None:
            raise ValueError("Пользователь не найден.")

        user = dict(base_row)
        if user["role"] == "Teacher":
            teacher_row = connection.execute(
                """
                SELECT teacher_id, department, subjects, institution_name, managed_group
                FROM teachers
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            if teacher_row:
                user.update(dict(teacher_row))
        elif user["role"] == "Student":
            student_row = connection.execute(
                """
                SELECT student_id, group_name, course, institution_name, assigned_teacher_id
                FROM students
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            if student_row:
                user.update(dict(student_row))
        return user
    finally:
        if owns_connection:
            connection.close()


def list_teachers() -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                t.teacher_id,
                u.full_name,
                u.email,
                t.department,
                t.subjects,
                t.institution_name,
                t.managed_group,
                COUNT(s.student_id) AS students_count
            FROM teachers t
            JOIN users u ON u.id = t.user_id
            LEFT JOIN students s ON s.assigned_teacher_id = t.teacher_id
            GROUP BY t.teacher_id, u.full_name, u.email, t.department, t.subjects, t.institution_name, t.managed_group
            ORDER BY u.full_name
            """,
            connection,
        )


def list_users() -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                u.id,
                u.role,
                u.full_name,
                u.email,
                u.is_active,
                u.created_at,
                COALESCE(t.teacher_id, s.student_id, '-') AS profile_id,
                COALESCE(t.institution_name, s.institution_name, '-') AS institution_name,
                COALESCE(t.managed_group, s.group_name, '-') AS group_name
            FROM users u
            LEFT JOIN teachers t ON t.user_id = u.id
            LEFT JOIN students s ON s.user_id = u.id
            ORDER BY u.role, u.full_name
            """,
            connection,
        )


def load_students_dataframe(user: dict[str, Any] | None = None) -> pd.DataFrame:
    query = """
        SELECT
            s.student_id,
            u.full_name AS student_name,
            u.email AS student_email,
            s.group_name,
            s.course,
            s.institution_name,
            s.assigned_teacher_id,
            teacher_user.full_name AS teacher_name,
            t.department,
            t.subjects,
            m.age,
            m.average_grade,
            m.attendance_rate,
            m.missed_deadlines,
            m.lms_activity,
            m.assignments_submitted,
            m.assignments_missed,
            m.average_lms_login_hour,
            m.inactive_days,
            m.test_results,
            m.discussion_participation,
            m.subject_load,
            m.sleep_score,
            m.stress_score,
            m.engagement_score,
            p.dropout_probability,
            p.burnout_probability,
            p.fail_subject_probability,
            p.ai_risk_score,
            p.ai_risk_group,
            p.engagement_risk_score,
            p.engagement_risk_group,
            p.intervention_priority,
            p.support_urgency_days,
            p.component_dropout,
            p.component_burnout,
            p.component_fail_subject,
            p.component_attendance,
            p.component_gpa,
            p.component_lms,
            p.component_deadlines,
            p.component_inactivity,
            p.explanation_summary,
            p.top_risk_factors,
            p.generated_at
        FROM students s
        JOIN users u ON u.id = s.user_id
        LEFT JOIN teachers t ON t.teacher_id = s.assigned_teacher_id
        LEFT JOIN users teacher_user ON teacher_user.id = t.user_id
        JOIN student_metrics m ON m.student_id = s.student_id
        LEFT JOIN predictions p ON p.student_id = s.student_id
    """
    filters = []
    params: list[Any] = []

    if user is not None:
        if user["role"] == "Teacher":
            filters.append("s.assigned_teacher_id = ?")
            params.append(user["teacher_id"])
        elif user["role"] == "Student":
            filters.append("s.student_id = ?")
            params.append(user["student_id"])

    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY p.ai_risk_score DESC, s.student_id ASC"

    with get_connection() as connection:
        df = pd.read_sql_query(query, connection, params=params)
        if df.empty:
            return df
        feedback_df = _load_latest_teacher_feedback(connection)
        checkins_df = _load_latest_student_checkins(connection)
        assessments_df = _load_latest_student_assessments(connection)
        df = (
            df.merge(feedback_df, on="student_id", how="left")
            .merge(checkins_df, on="student_id", how="left")
            .merge(assessments_df, on="student_id", how="left")
        )
    return _apply_contextual_diagnostics(df)


def _load_latest_teacher_feedback(connection: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT tf.student_id, tf.activity_score, tf.behavior_score, tf.concern_level, tf.observation_text, tf.created_at AS teacher_feedback_at
        FROM teacher_feedback tf
        JOIN (
            SELECT student_id, MAX(id) AS last_id
            FROM teacher_feedback
            GROUP BY student_id
        ) latest ON latest.last_id = tf.id
        """,
        connection,
    )


def _load_latest_student_checkins(connection: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT
            sc.student_id,
            sc.week_label,
            sc.energy_level,
            sc.stress_level,
            sc.mood_level,
            sc.workload_level,
            sc.burnout_test_score,
            sc.fatigue_test_score,
            sc.notes,
            sc.created_at AS checkin_at
        FROM student_checkins sc
        JOIN (
            SELECT student_id, MAX(id) AS last_id
            FROM student_checkins
            GROUP BY student_id
        ) latest ON latest.last_id = sc.id
        """,
        connection,
    )


def _load_latest_student_assessments(connection: sqlite3.Connection) -> pd.DataFrame:
    assessments = pd.read_sql_query(
        """
        SELECT sa.student_id, sa.test_code, sa.test_name, sa.score, sa.max_score, sa.severity, sa.created_at
        FROM student_assessments sa
        JOIN (
            SELECT student_id, test_code, MAX(id) AS last_id
            FROM student_assessments
            GROUP BY student_id, test_code
        ) latest ON latest.last_id = sa.id
        """,
        connection,
    )
    if assessments.empty:
        columns = ["student_id", "latest_test_name", "latest_test_severity", "latest_test_at"]
        for code in TEST_DEFINITIONS:
            columns.extend([f"{code}_test_score", f"{code}_test_max_score", f"{code}_test_severity"])
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for student_id, student_df in assessments.groupby("student_id"):
        payload: dict[str, Any] = {"student_id": student_id}
        latest_row = student_df.sort_values("created_at").iloc[-1]
        payload["latest_test_name"] = latest_row["test_name"]
        payload["latest_test_severity"] = latest_row["severity"]
        payload["latest_test_at"] = latest_row["created_at"]
        for code in TEST_DEFINITIONS:
            match = student_df.loc[student_df["test_code"] == code]
            if match.empty:
                payload[f"{code}_test_score"] = 0
                payload[f"{code}_test_max_score"] = 20
                payload[f"{code}_test_severity"] = ""
            else:
                row = match.iloc[-1]
                payload[f"{code}_test_score"] = int(row["score"])
                payload[f"{code}_test_max_score"] = int(row["max_score"])
                payload[f"{code}_test_severity"] = row["severity"]
        rows.append(payload)
    return pd.DataFrame(rows)


def _apply_contextual_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    working_df = df.copy()
    numeric_defaults = {
        "activity_score": 3,
        "behavior_score": 3,
        "concern_level": 2,
        "energy_level": 3,
        "stress_level": 3,
        "mood_level": 3,
        "workload_level": 3,
        "burnout_test_score": 50,
        "fatigue_test_score": 50,
    }
    for code in TEST_DEFINITIONS:
        numeric_defaults[f"{code}_test_score"] = 0
        numeric_defaults[f"{code}_test_max_score"] = 20
    for column, value in numeric_defaults.items():
        if column in working_df.columns:
            working_df[column] = working_df[column].fillna(value)
        else:
            working_df[column] = value
    for column in ["observation_text", "notes", "week_label", "teacher_feedback_at", "checkin_at", "latest_test_name", "latest_test_severity", "latest_test_at"]:
        if column in working_df.columns:
            working_df[column] = working_df[column].fillna("")
        else:
            working_df[column] = ""
    for code in TEST_DEFINITIONS:
        severity_column = f"{code}_test_severity"
        if severity_column in working_df.columns:
            working_df[severity_column] = working_df[severity_column].fillna("")
        else:
            working_df[severity_column] = ""

    working_df["base_ai_risk_score"] = working_df["ai_risk_score"].fillna(0.0)
    working_df["base_burnout_probability"] = working_df["burnout_probability"].fillna(0.0)
    working_df["base_dropout_probability"] = working_df["dropout_probability"].fillna(0.0)
    working_df["base_fail_subject_probability"] = working_df["fail_subject_probability"].fillna(0.0)

    ai_scores: list[float] = []
    burnout_scores: list[float] = []
    dropout_scores: list[float] = []
    fail_scores: list[float] = []
    groups: list[str] = []
    priorities: list[str] = []
    slas: list[int] = []
    summaries: list[str] = []
    deltas: list[float] = []

    for index, row in working_df.iterrows():
        teacher_pressure = max(0, 3 - float(row["activity_score"])) * 4 + max(0, 3 - float(row["behavior_score"])) * 3 + max(0, float(row["concern_level"]) - 2) * 4
        student_pressure = max(0, 3 - float(row["energy_level"])) * 3 + max(0, float(row["stress_level"]) - 3) * 4 + max(0, 3 - float(row["mood_level"])) * 3
        workload_pressure = max(0, float(row["workload_level"]) - 3) * 2
        test_pressure = max(0, float(row["burnout_test_score"]) - 60) * 0.20 + max(0, float(row["fatigue_test_score"]) - 60) * 0.12
        note_pressure = _keyword_pressure(str(row["observation_text"])) + _keyword_pressure(str(row["notes"]))
        assessment_pressure, assessment_signals, assessment_recommendations = assessment_delta_from_row(row)
        total_delta = round(teacher_pressure + student_pressure + workload_pressure + test_pressure + note_pressure + assessment_pressure, 1)

        burnout_probability = min(1.0, max(0.0, float(row["base_burnout_probability"]) + total_delta / 200))
        dropout_probability = min(1.0, max(0.0, float(row["base_dropout_probability"]) + (teacher_pressure + note_pressure) / 250))
        fail_probability = min(1.0, max(0.0, float(row["base_fail_subject_probability"]) + (teacher_pressure + workload_pressure) / 260))
        ai_risk_score = min(100.0, max(0.0, float(row["base_ai_risk_score"]) + total_delta))
        risk_group = assign_risk_group(ai_risk_score)
        priority = assign_intervention_priority(ai_risk_score, dropout_probability, burnout_probability)

        ai_scores.append(round(ai_risk_score, 1))
        burnout_scores.append(round(burnout_probability, 4))
        dropout_scores.append(round(dropout_probability, 4))
        fail_scores.append(round(fail_probability, 4))
        groups.append(risk_group)
        priorities.append(priority)
        slas.append(priority_to_sla(priority))
        summaries.append(_build_diagnostic_summary(row, total_delta, risk_group, assessment_signals))
        deltas.append(total_delta)
        working_df.at[index, "assessment_recommendations"] = json.dumps(assessment_recommendations, ensure_ascii=False)
        working_df.at[index, "assessment_risk_delta"] = assessment_pressure
        working_df.at[index, "assessment_signals_text"] = ", ".join(assessment_signals)

    working_df["contextual_risk_delta"] = deltas
    working_df["ai_risk_score"] = ai_scores
    working_df["burnout_probability"] = burnout_scores
    working_df["dropout_probability"] = dropout_scores
    working_df["fail_subject_probability"] = fail_scores
    working_df["ai_risk_group"] = groups
    working_df["intervention_priority"] = priorities
    working_df["support_urgency_days"] = slas
    working_df["diagnostic_summary"] = summaries
    return working_df


def _keyword_pressure(text: str) -> float:
    lowered = text.lower()
    score = 0.0
    for keyword, weight in RISK_KEYWORDS.items():
        if keyword in lowered:
            score += weight
    return score


def _build_diagnostic_summary(row: pd.Series, total_delta: float, risk_group: str, assessment_signals: list[str] | None = None) -> str:
    signals: list[str] = []
    if float(row["concern_level"]) >= 4:
        signals.append("преподаватель отметил выраженную зону риска")
    if float(row["stress_level"]) >= 4:
        signals.append("у студента высокий уровень стресса")
    if float(row["burnout_test_score"]) >= 70:
        signals.append("тест на выгорание показывает неблагоприятный результат")
    if float(row["energy_level"]) <= 2:
        signals.append("снижена энергия в течение недели")
    if assessment_signals:
        signals.extend(assessment_signals)
    if not signals:
        signals.append("критичных дополнительных сигналов не зафиксировано")
    return f"Текущая диагностика: {risk_group.lower()}. Дополнительная корректировка риска составила {total_delta:.1f} балла. Основные сигналы: {', '.join(signals)}."


def _build_test_based_recommendations(student_row: pd.Series) -> list[str]:
    raw_value = student_row.get("assessment_recommendations", "[]")
    try:
        items = json.loads(raw_value) if isinstance(raw_value, str) else []
    except json.JSONDecodeError:
        items = []
    unique_items: list[str] = []
    seen = set()
    for item in items:
        if item and item not in seen:
            unique_items.append(item)
            seen.add(item)
    return unique_items[:5]


def get_student_record(student_id: str, user: dict[str, Any] | None = None) -> pd.Series | None:
    df = load_students_dataframe(user=user)
    matches = df.loc[df["student_id"] == student_id]
    if matches.empty:
        return None
    return matches.iloc[0]


def get_student_recommendations(student_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        recommendations_df = pd.read_sql_query(
            """
            SELECT recommendation_rank, priority, recommendation_text, created_at
            FROM recommendations
            WHERE student_id = ?
            ORDER BY recommendation_rank ASC
            """,
            connection,
            params=[student_id],
        )
    student_row = get_student_record(student_id)
    if student_row is not None:
        extra_items = _build_test_based_recommendations(student_row)
        if extra_items:
            extra_df = pd.DataFrame(
                [
                    {
                        "recommendation_rank": len(recommendations_df) + index + 1,
                        "priority": "По результатам тестов",
                        "recommendation_text": item,
                        "created_at": now_iso(),
                    }
                    for index, item in enumerate(extra_items)
                ]
            )
            recommendations_df = pd.concat([recommendations_df, extra_df], ignore_index=True)
    return recommendations_df


def get_alerts(user: dict[str, Any] | None = None) -> pd.DataFrame:
    query = """
        SELECT
            a.student_id,
            a.teacher_id,
            a.audience,
            a.severity,
            a.alert_type,
            a.message,
            a.created_at,
            u.full_name AS student_name
        FROM alerts a
        JOIN students s ON s.student_id = a.student_id
        JOIN users u ON u.id = s.user_id
    """
    filters = []
    params: list[Any] = []

    if user is not None:
        if user["role"] == "Teacher":
            filters.append("a.teacher_id = ? AND a.audience = 'Teacher'")
            params.append(user["teacher_id"])
        elif user["role"] == "Student":
            filters.append("a.student_id = ? AND a.audience = 'Student'")
            params.append(user["student_id"])

    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY a.created_at DESC"

    with get_connection() as connection:
        alerts_df = pd.read_sql_query(query, connection, params=params)

    students_df = load_students_dataframe(user=user if user and user["role"] != "Admin" else None)
    dynamic_rows: list[dict[str, Any]] = []
    if not students_df.empty:
        for _, row in students_df.iterrows():
            if float(row.get("contextual_risk_delta", 0)) >= 10 and (user is None or user["role"] in {"Teacher", "Admin"}):
                dynamic_rows.append(
                    {
                        "student_id": row["student_id"],
                        "teacher_id": row.get("assigned_teacher_id"),
                        "audience": "Teacher",
                        "severity": "Важно",
                        "alert_type": "Наблюдения",
                        "message": "Новые данные преподавателя или студента усилили диагностику риска.",
                        "created_at": row.get("checkin_at") or row.get("teacher_feedback_at") or now_iso(),
                        "student_name": row["student_name"],
                    }
                )
            if str(row.get("latest_test_severity", "")) == "Высокий":
                if user is None or user["role"] in {"Teacher", "Admin"}:
                    dynamic_rows.append(
                        {
                            "student_id": row["student_id"],
                            "teacher_id": row.get("assigned_teacher_id"),
                            "audience": "Teacher",
                            "severity": "Важно",
                            "alert_type": "Результат теста",
                            "message": f"Студент показал высокий риск по тесту «{row.get('latest_test_name', 'без названия')}».",
                            "created_at": row.get("latest_test_at") or now_iso(),
                            "student_name": row["student_name"],
                        }
                    )
                if user is not None and user["role"] == "Student":
                    dynamic_rows.append(
                        {
                            "student_id": row["student_id"],
                            "teacher_id": row.get("assigned_teacher_id"),
                            "audience": "Student",
                            "severity": "Важно",
                            "alert_type": "Результат теста",
                            "message": f"Тест «{row.get('latest_test_name', 'без названия')}» показал высокую нагрузку. Лучше обсудить это с преподавателем.",
                            "created_at": row.get("latest_test_at") or now_iso(),
                            "student_name": row["student_name"],
                        }
                    )
            if user is not None and user["role"] == "Student" and float(row.get("burnout_test_score", 50)) >= 70:
                dynamic_rows.append(
                    {
                        "student_id": row["student_id"],
                        "teacher_id": row.get("assigned_teacher_id"),
                        "audience": "Student",
                        "severity": "Важно",
                        "alert_type": "Самочувствие",
                        "message": "По результатам вашего недельного опроса стоит снизить нагрузку и написать преподавателю.",
                        "created_at": row.get("checkin_at") or now_iso(),
                        "student_name": row["student_name"],
                    }
                )

    if dynamic_rows:
        alerts_df = pd.concat([alerts_df, pd.DataFrame(dynamic_rows)], ignore_index=True)
        alerts_df = alerts_df.sort_values("created_at", ascending=False, ignore_index=True)
    return alerts_df


def create_teacher_account(payload: dict[str, Any], actor_user_id: int | None = None) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            email = normalize_email(payload["email"])
            if _profile_exists(connection, "users", "email", email):
                return False, "Пользователь с такой электронной почтой уже существует."
            if _profile_exists(connection, "teachers", "teacher_id", payload["teacher_id"]):
                return False, "Такой идентификатор преподавателя уже используется."

            user_id = _create_user(connection, "Teacher", email, payload["password"], payload["full_name"])
            connection.execute(
                """
                INSERT INTO teachers (user_id, teacher_id, department, subjects, institution_name, managed_group)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    payload["teacher_id"],
                    payload["department"],
                    payload["subjects"],
                    payload["institution_name"],
                    payload["managed_group"],
                ),
            )
            _log_activity(
                connection,
                actor_user_id,
                "create_teacher_account",
                "teacher",
                payload["teacher_id"],
                payload["full_name"],
                {
                    "email": email,
                    "institution_name": payload["institution_name"],
                    "managed_group": payload["managed_group"],
                },
            )
            connection.commit()
        return True, "Преподаватель зарегистрирован."
    except sqlite3.IntegrityError:
        return False, "Не удалось сохранить преподавателя. Проверьте уникальность данных."


def create_student_account(
    payload: dict[str, Any],
    random_state: int = 42,
    actor_user_id: int | None = None,
) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            email = normalize_email(payload["email"])
            if _profile_exists(connection, "users", "email", email):
                return False, "Пользователь с такой электронной почтой уже существует."
            if _profile_exists(connection, "students", "student_id", payload["student_id"]):
                return False, "Такой идентификатор студента уже используется."

            assigned_teacher_id = payload.get("assigned_teacher_id") or _find_matching_teacher(
                connection,
                payload["institution_name"],
                payload["group_name"],
            )
            user_id = _create_user(connection, "Student", email, payload["password"], payload["full_name"])
            connection.execute(
                """
                INSERT INTO students (user_id, student_id, group_name, course, institution_name, assigned_teacher_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    payload["student_id"],
                    payload["group_name"],
                    int(payload["course"]),
                    payload["institution_name"],
                    assigned_teacher_id,
                ),
            )

            seed = random_state + _table_count(connection, "students") + 7
            metric_row = generate_synthetic_students(1, random_state=seed).iloc[0].to_dict()
            metric_row["student_id"] = payload["student_id"]
            metric_row["course"] = int(payload["course"])
            _insert_metric_row(connection, metric_row)
            _log_activity(
                connection,
                actor_user_id,
                "create_student_account",
                "student",
                payload["student_id"],
                payload["full_name"],
                {
                    "email": email,
                    "institution_name": payload["institution_name"],
                    "group_name": payload["group_name"],
                    "assigned_teacher_id": assigned_teacher_id,
                },
            )
            connection.commit()

        refresh_predictions(random_state=random_state, retrain=False)
        if assigned_teacher_id:
            return True, f"Студент зарегистрирован и автоматически прикреплён к преподавателю {assigned_teacher_id}."
        return True, "Студент зарегистрирован. Подходящий преподаватель пока не найден."
    except sqlite3.IntegrityError:
        return False, "Не удалось сохранить студента. Проверьте корректность введённых данных."


def create_student_account_for_teacher(teacher_user: dict[str, Any], payload: dict[str, Any], random_state: int = 42) -> tuple[bool, str]:
    return create_student_account(
        {
            "student_id": payload["student_id"],
            "full_name": payload["full_name"],
            "email": payload["email"],
            "password": payload["password"],
            "group_name": teacher_user["managed_group"],
            "institution_name": teacher_user["institution_name"],
            "course": int(payload["course"]),
            "assigned_teacher_id": teacher_user["teacher_id"],
        },
        actor_user_id=int(teacher_user["id"]),
        random_state=random_state,
    )


def _find_matching_teacher(connection: sqlite3.Connection, institution_name: str, group_name: str) -> str | None:
    row = connection.execute(
        """
        SELECT teacher_id
        FROM teachers
        WHERE LOWER(TRIM(institution_name)) = LOWER(TRIM(?))
          AND LOWER(TRIM(managed_group)) = LOWER(TRIM(?))
        ORDER BY id
        LIMIT 1
        """,
        (institution_name, group_name),
    ).fetchone()
    return str(row["teacher_id"]) if row else None


def _profile_exists(connection: sqlite3.Connection, table_name: str, column_name: str, value: Any) -> bool:
    result = connection.execute(
        f"SELECT 1 FROM {table_name} WHERE {column_name} = ? LIMIT 1",
        (value,),
    ).fetchone()
    return result is not None


def update_user_account(user_id: int, full_name: str, email: str, actor_user_id: int | None = None) -> tuple[bool, str]:
    normalized_email = normalize_email(email)
    if not full_name.strip():
        return False, "Укажите ФИО пользователя."
    if not normalized_email:
        return False, "Укажите электронную почту."

    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, full_name, email FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        if row is None:
            return False, "Пользователь не найден."

        duplicate = connection.execute(
            "SELECT id FROM users WHERE email = ? AND id <> ?",
            (normalized_email, int(user_id)),
        ).fetchone()
        if duplicate is not None:
            return False, "Пользователь с такой электронной почтой уже существует."

        connection.execute(
            """
            UPDATE users
            SET full_name = ?, email = ?
            WHERE id = ?
            """,
            (full_name.strip(), normalized_email, int(user_id)),
        )
        _log_activity(
            connection,
            actor_user_id,
            "update_user_account",
            "user",
            user_id,
            full_name.strip(),
            {
                "old_full_name": row["full_name"],
                "old_email": row["email"],
                "new_full_name": full_name.strip(),
                "new_email": normalized_email,
            },
        )
        connection.commit()
    return True, "Данные пользователя обновлены."


def set_user_active_status(user_id: int, is_active: bool, actor_user_id: int | None = None) -> tuple[bool, str]:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, role, is_active, full_name FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        if row is None:
            return False, "Пользователь не найден."

        if int(row["role"] == "Admin") and not is_active and int(row["is_active"]) == 1:
            active_admins = connection.execute(
                "SELECT COUNT(*) AS cnt FROM users WHERE role = 'Admin' AND is_active = 1 AND id <> ?",
                (int(user_id),),
            ).fetchone()
            if active_admins is not None and int(active_admins["cnt"]) == 0:
                return False, "Нельзя деактивировать последнего активного администратора."

        connection.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (1 if is_active else 0, int(user_id)),
        )
        _log_activity(
            connection,
            actor_user_id,
            "set_user_active_status",
            "user",
            user_id,
            row["full_name"],
            {"is_active": bool(is_active)},
        )
        connection.commit()
    return True, "Статус доступа обновлён."


def reset_user_password(user_id: int, new_password: str, actor_user_id: int | None = None) -> tuple[bool, str]:
    if len(new_password.strip()) < 8:
        return False, "Пароль должен содержать не менее 8 символов."

    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, full_name FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        if row is None:
            return False, "Пользователь не найден."

        connection.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(new_password.strip()), int(user_id)),
        )
        _log_activity(
            connection,
            actor_user_id,
            "reset_user_password",
            "user",
            user_id,
            row["full_name"],
        )
        connection.commit()
    return True, "Пароль сброшен."


def assign_teacher(student_id: str, teacher_id: str | None, actor_user_id: int | None = None) -> tuple[bool, str]:
    with get_connection() as connection:
        student_row = connection.execute(
            """
            SELECT s.student_id, u.full_name AS student_name
            FROM students s
            JOIN users u ON u.id = s.user_id
            WHERE s.student_id = ?
            """,
            (student_id,),
        ).fetchone()
        if student_row is None:
            return False, "Студент не найден."

        if teacher_id:
            teacher_row = connection.execute(
                "SELECT teacher_id FROM teachers WHERE teacher_id = ?",
                (teacher_id,),
            ).fetchone()
            if teacher_row is None:
                return False, "Выбранный преподаватель не найден."

        connection.execute(
            "UPDATE students SET assigned_teacher_id = ? WHERE student_id = ?",
            (teacher_id or None, student_id),
        )
        _log_activity(
            connection,
            actor_user_id,
            "assign_teacher",
            "student",
            student_id,
            student_row["student_name"],
            {"assigned_teacher_id": teacher_id},
        )
        connection.commit()
    refresh_predictions(retrain=False)
    if teacher_id:
        return True, "Связь со студентом обновлена."
    return True, "Для студента включено автоматическое назначение преподавателя."


def update_student_directory(
    student_id: str,
    institution_name: str,
    group_name: str,
    teacher_id: str | None = None,
    preserve_existing_teacher: bool = False,
    actor_user_id: int | None = None,
) -> tuple[bool, str]:
    if not institution_name.strip():
        return False, "Укажите учреждение."
    if not group_name.strip():
        return False, "Укажите группу."

    with get_connection() as connection:
        current_row = connection.execute(
            """
            SELECT s.assigned_teacher_id, s.institution_name, s.group_name, u.full_name AS student_name
            FROM students s
            JOIN users u ON u.id = s.user_id
            WHERE s.student_id = ?
            """,
            (student_id,),
        ).fetchone()
        if current_row is None:
            return False, "Студент не найден."

        if preserve_existing_teacher:
            resolved_teacher_id = current_row["assigned_teacher_id"]
        elif teacher_id:
            teacher_row = connection.execute(
                "SELECT teacher_id FROM teachers WHERE teacher_id = ?",
                (teacher_id,),
            ).fetchone()
            if teacher_row is None:
                return False, "Выбранный преподаватель не найден."
            resolved_teacher_id = teacher_id
        else:
            resolved_teacher_id = _find_matching_teacher(connection, institution_name, group_name)

        connection.execute(
            """
            UPDATE students
            SET institution_name = ?, group_name = ?, assigned_teacher_id = ?
            WHERE student_id = ?
            """,
            (institution_name.strip(), group_name.strip(), resolved_teacher_id, student_id),
        )
        _log_activity(
            connection,
            actor_user_id,
            "update_student_directory",
            "student",
            student_id,
            current_row["student_name"],
            {
                "old_institution_name": current_row["institution_name"],
                "old_group_name": current_row["group_name"],
                "old_teacher_id": current_row["assigned_teacher_id"],
                "new_institution_name": institution_name.strip(),
                "new_group_name": group_name.strip(),
                "new_teacher_id": resolved_teacher_id,
            },
        )
        connection.commit()
    refresh_predictions(retrain=False)
    if resolved_teacher_id:
        return True, f"Данные студента обновлены. Преподаватель: {resolved_teacher_id}."
    return True, "Данные студента обновлены. Подходящий преподаватель пока не найден."


def update_student_academic_metrics(
    teacher_id: str,
    student_id: str,
    average_grade: float,
    attendance_rate: float,
    actor_user_id: int | None = None,
) -> tuple[bool, str]:
    normalized_grade = round(min(5.0, max(2.0, float(average_grade))), 2)
    normalized_attendance = round(min(100.0, max(0.0, float(attendance_rate))), 1)

    with get_connection() as connection:
        student_row = connection.execute(
            """
            SELECT assigned_teacher_id
            FROM students
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()
        if student_row is None:
            return False, "Студент не найден."
        if str(student_row["assigned_teacher_id"] or "") != str(teacher_id):
            return False, "Вы можете менять показатели только у своих студентов."

        metric_row = connection.execute(
            "SELECT 1 FROM student_metrics WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if metric_row is None:
            return False, "Для этого студента ещё нет учебных метрик."

        connection.execute(
            """
            UPDATE student_metrics
            SET average_grade = ?, attendance_rate = ?, updated_at = ?
            WHERE student_id = ?
            """,
            (normalized_grade, normalized_attendance, now_iso(), student_id),
        )
        _log_activity(
            connection,
            actor_user_id,
            "update_student_academic_metrics",
            "student",
            student_id,
            student_id,
            {"average_grade": normalized_grade, "attendance_rate": normalized_attendance},
        )
        connection.commit()

    refresh_predictions(retrain=False)
    return True, "Средний балл и посещаемость обновлены. Диагностика пересчитана."


def get_user_delete_summary(user_id: int) -> dict[str, Any] | None:
    with get_connection() as connection:
        user_row = connection.execute(
            "SELECT id, role, full_name, email, is_active FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        if user_row is None:
            return None

        summary: dict[str, Any] = dict(user_row)
        summary["related_counts"] = {}

        if summary["role"] == "Teacher":
            teacher_row = connection.execute(
                "SELECT teacher_id FROM teachers WHERE user_id = ?",
                (int(user_id),),
            ).fetchone()
            teacher_id = teacher_row["teacher_id"] if teacher_row else ""
            summary["profile_id"] = teacher_id
            summary["related_counts"] = {
                "students_reassigned": int(connection.execute("SELECT COUNT(*) FROM students WHERE assigned_teacher_id = ?", (teacher_id,)).fetchone()[0]),
                "messages": int(connection.execute("SELECT COUNT(*) FROM teacher_messages WHERE teacher_id = ?", (teacher_id,)).fetchone()[0]),
                "feedback_entries": int(connection.execute("SELECT COUNT(*) FROM teacher_feedback WHERE teacher_id = ?", (teacher_id,)).fetchone()[0]),
                "custom_tests": int(connection.execute("SELECT COUNT(*) FROM custom_tests WHERE teacher_id = ?", (teacher_id,)).fetchone()[0]),
                "subjects": int(connection.execute("SELECT COUNT(*) FROM group_subjects WHERE teacher_id = ?", (teacher_id,)).fetchone()[0]),
                "attendance_records": int(connection.execute("SELECT COUNT(*) FROM attendance_records WHERE teacher_id = ?", (teacher_id,)).fetchone()[0]),
                "grade_records": int(connection.execute("SELECT COUNT(*) FROM grade_records WHERE teacher_id = ?", (teacher_id,)).fetchone()[0]),
            }
        elif summary["role"] == "Student":
            student_row = connection.execute(
                "SELECT student_id FROM students WHERE user_id = ?",
                (int(user_id),),
            ).fetchone()
            student_id = student_row["student_id"] if student_row else ""
            summary["profile_id"] = student_id
            summary["related_counts"] = {
                "messages": int(connection.execute("SELECT COUNT(*) FROM teacher_messages WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "feedback_entries": int(connection.execute("SELECT COUNT(*) FROM teacher_feedback WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "checkins": int(connection.execute("SELECT COUNT(*) FROM student_checkins WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "wellbeing_tests": int(connection.execute("SELECT COUNT(*) FROM student_assessments WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "training_cases": int(connection.execute("SELECT COUNT(*) FROM training_case_attempts WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "custom_test_attempts": int(connection.execute("SELECT COUNT(*) FROM custom_test_attempts WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "reflections": int(connection.execute("SELECT COUNT(*) FROM learning_reflections WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "module_assessments": int(connection.execute("SELECT COUNT(*) FROM module_assessment_attempts WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "recommendations": int(connection.execute("SELECT COUNT(*) FROM recommendations WHERE student_id = ?", (student_id,)).fetchone()[0]),
                "alerts": int(connection.execute("SELECT COUNT(*) FROM alerts WHERE student_id = ?", (student_id,)).fetchone()[0]),
            }
        else:
            summary["profile_id"] = "ADMIN"
        return summary


def delete_user(user_id: int, actor_user_id: int | None = None) -> tuple[bool, str]:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, role, is_active, full_name, email FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        if row is None:
            return False, "Пользователь не найден."

        if int(row["role"] == "Admin") and int(row["is_active"]) == 1:
            active_admins = connection.execute(
                "SELECT COUNT(*) AS cnt FROM users WHERE role = 'Admin' AND is_active = 1 AND id <> ?",
                (int(user_id),),
            ).fetchone()
            if active_admins is not None and int(active_admins["cnt"]) == 0:
                return False, "Нельзя удалить последнего активного администратора."

        _log_activity(
            connection,
            actor_user_id,
            "delete_user",
            "user",
            user_id,
            row["full_name"],
            {"role": row["role"], "email": row["email"]},
        )
        connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        connection.commit()
    refresh_predictions(retrain=False)
    return True, "Пользователь удалён."


def save_learning_reflection(
    student_id: str,
    module_slug: str,
    artifact_type: str,
    title: str,
    reflection_text: str,
    action_plan: str = "",
    success_criteria: str = "",
    next_review_at: str | None = None,
    case_id: str | None = None,
    actor_user_id: int | None = None,
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO learning_reflections (
                student_id, module_slug, artifact_type, title, reflection_text,
                action_plan, success_criteria, next_review_at, case_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                module_slug.strip(),
                artifact_type.strip() or "reflection",
                title.strip(),
                reflection_text.strip(),
                action_plan.strip(),
                success_criteria.strip(),
                next_review_at or None,
                case_id or None,
                now_iso(),
            ),
        )
        _log_activity(
            connection,
            actor_user_id,
            "save_learning_reflection",
            "student",
            student_id,
            title.strip(),
            {"artifact_type": artifact_type.strip() or "reflection", "module_slug": module_slug.strip()},
        )
        connection.commit()


def list_learning_reflections(student_id: str | None = None, teacher_id: str | None = None) -> pd.DataFrame:
    query = """
        SELECT
            lr.id,
            lr.student_id,
            student_user.full_name AS student_name,
            lr.module_slug,
            lr.artifact_type,
            lr.title,
            lr.reflection_text,
            lr.action_plan,
            lr.success_criteria,
            lr.next_review_at,
            lr.case_id,
            lr.created_at
        FROM learning_reflections lr
        JOIN students s ON s.student_id = lr.student_id
        JOIN users student_user ON student_user.id = s.user_id
    """
    params: list[Any] = []
    filters: list[str] = []
    if student_id:
        filters.append("lr.student_id = ?")
        params.append(student_id)
    if teacher_id:
        filters.append("s.assigned_teacher_id = ?")
        params.append(teacher_id)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY lr.id DESC"

    with get_connection() as connection:
        return pd.read_sql_query(query, connection, params=params)


def record_module_assessment_attempt(
    student_id: str,
    assessment_code: str,
    assessment_title: str,
    answers: dict[str, str],
    details: list[dict[str, Any]],
    actor_user_id: int | None = None,
) -> dict[str, Any]:
    score = int(sum(1 for detail in details if bool(detail.get("is_correct"))))
    max_score = int(len(details))
    percent = round((score / max_score) * 100, 1) if max_score else 0.0
    payload = {
        "student_id": student_id,
        "assessment_code": assessment_code,
        "assessment_title": assessment_title,
        "score": score,
        "max_score": max_score,
        "percent": percent,
        "answers_json": json.dumps(answers, ensure_ascii=False),
        "details_json": json.dumps(details, ensure_ascii=False),
        "created_at": now_iso(),
    }
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO module_assessment_attempts (
                student_id, assessment_code, assessment_title, score, max_score, percent,
                answers_json, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["student_id"],
                payload["assessment_code"],
                payload["assessment_title"],
                payload["score"],
                payload["max_score"],
                payload["percent"],
                payload["answers_json"],
                payload["details_json"],
                payload["created_at"],
            ),
        )
        _log_activity(
            connection,
            actor_user_id,
            "record_module_assessment_attempt",
            "student",
            student_id,
            assessment_title,
            {"assessment_code": assessment_code, "percent": percent},
        )
        connection.commit()
    return payload


def save_intervention_plan(
    teacher_id: str,
    student_id: str,
    title: str,
    risk_focus: str,
    action_steps: str,
    success_criteria: str,
    review_date: str | None = None,
    status: str = "planned",
    actor_user_id: int | None = None,
) -> tuple[bool, str]:
    if not title.strip():
        return False, "Укажите название плана сопровождения."
    if not action_steps.strip():
        return False, "Опишите шаги сопровождения."
    if not success_criteria.strip():
        return False, "Укажите критерии проверки."

    with get_connection() as connection:
        student_row = connection.execute(
            """
            SELECT s.student_id, s.assigned_teacher_id, u.full_name AS student_name
            FROM students s
            JOIN users u ON u.id = s.user_id
            WHERE s.student_id = ?
            """,
            (student_id,),
        ).fetchone()
        if student_row is None:
            return False, "Студент не найден."
        if str(student_row["assigned_teacher_id"] or "") != str(teacher_id):
            return False, "Можно создавать планы только для своих студентов."

        created_at = now_iso()
        connection.execute(
            """
            INSERT INTO intervention_plans (
                student_id, teacher_id, title, risk_focus, action_steps,
                success_criteria, review_date, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                teacher_id,
                title.strip(),
                risk_focus.strip(),
                action_steps.strip(),
                success_criteria.strip(),
                review_date or None,
                status.strip() or "planned",
                created_at,
                created_at,
            ),
        )
        _log_activity(
            connection,
            actor_user_id,
            "create_intervention_plan",
            "student",
            student_id,
            student_row["student_name"],
            {"title": title.strip(), "risk_focus": risk_focus.strip(), "review_date": review_date},
        )
        connection.commit()
    return True, "План сопровождения сохранён."


def list_intervention_plans(
    student_id: str | None = None,
    teacher_id: str | None = None,
    status: str | None = None,
) -> pd.DataFrame:
    query = """
        SELECT
            ip.id,
            ip.student_id,
            ip.teacher_id,
            student_user.full_name AS student_name,
            teacher_user.full_name AS teacher_name,
            s.group_name,
            ip.title,
            ip.risk_focus,
            ip.action_steps,
            ip.success_criteria,
            ip.review_date,
            ip.status,
            ip.created_at,
            ip.updated_at
        FROM intervention_plans ip
        JOIN students s ON s.student_id = ip.student_id
        JOIN users student_user ON student_user.id = s.user_id
        JOIN teachers t ON t.teacher_id = ip.teacher_id
        JOIN users teacher_user ON teacher_user.id = t.user_id
    """
    filters: list[str] = []
    params: list[Any] = []
    if student_id:
        filters.append("ip.student_id = ?")
        params.append(student_id)
    if teacher_id:
        filters.append("ip.teacher_id = ?")
        params.append(teacher_id)
    if status:
        filters.append("ip.status = ?")
        params.append(status)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY ip.updated_at DESC, ip.id DESC"

    with get_connection() as connection:
        return pd.read_sql_query(query, connection, params=params)


def update_intervention_plan_status(
    plan_id: int,
    teacher_id: str,
    status: str,
    actor_user_id: int | None = None,
) -> tuple[bool, str]:
    allowed_statuses = {"planned", "in_progress", "completed", "on_hold"}
    normalized_status = status.strip()
    if normalized_status not in allowed_statuses:
        return False, "Недопустимый статус плана."

    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, student_id, title
            FROM intervention_plans
            WHERE id = ? AND teacher_id = ?
            """,
            (int(plan_id), teacher_id),
        ).fetchone()
        if row is None:
            return False, "План сопровождения не найден."

        connection.execute(
            """
            UPDATE intervention_plans
            SET status = ?, updated_at = ?
            WHERE id = ?
            """,
            (normalized_status, now_iso(), int(plan_id)),
        )
        _log_activity(
            connection,
            actor_user_id,
            "update_intervention_plan_status",
            "student",
            row["student_id"],
            row["title"],
            {"status": normalized_status, "plan_id": int(plan_id)},
        )
        connection.commit()
    return True, "Статус плана сопровождения обновлён."


def list_activity_log(limit: int = 200) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            f"""
            SELECT
                al.id,
                al.created_at,
                COALESCE(actor_user.full_name, 'Системное действие') AS actor_name,
                COALESCE(al.actor_role, '-') AS actor_role,
                al.action_type,
                al.subject_type,
                al.subject_id,
                al.subject_label,
                al.details_json
            FROM activity_log al
            LEFT JOIN users actor_user ON actor_user.id = al.actor_user_id
            ORDER BY al.id DESC
            LIMIT {int(limit)}
            """,
            connection,
        )


def list_module_assessment_attempts(student_id: str | None = None, teacher_id: str | None = None) -> pd.DataFrame:
    query = """
        SELECT
            maa.id,
            maa.student_id,
            student_user.full_name AS student_name,
            maa.assessment_code,
            maa.assessment_title,
            maa.score,
            maa.max_score,
            maa.percent,
            maa.answers_json,
            maa.details_json,
            maa.created_at
        FROM module_assessment_attempts maa
        JOIN students s ON s.student_id = maa.student_id
        JOIN users student_user ON student_user.id = s.user_id
    """
    params: list[Any] = []
    filters: list[str] = []
    if student_id:
        filters.append("maa.student_id = ?")
        params.append(student_id)
    if teacher_id:
        filters.append("s.assigned_teacher_id = ?")
        params.append(teacher_id)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY maa.id DESC"

    with get_connection() as connection:
        return pd.read_sql_query(query, connection, params=params)


def replace_metrics_for_existing_students(df: pd.DataFrame, random_state: int = 42) -> dict:
    clean_df = clean_student_data(df, random_state=random_state)
    with get_connection() as connection:
        students_df = pd.read_sql_query(
            "SELECT student_id, course FROM students WHERE student_id IS NOT NULL ORDER BY student_id",
            connection,
        )
        if students_df.empty:
            raise RuntimeError("В системе нет студентов для обновления метрик.")

        target_count = len(students_df)
        if len(clean_df) < target_count:
            missing_df = generate_synthetic_students(target_count - len(clean_df), random_state=random_state + 99)
            clean_df = pd.concat([clean_df, missing_df], ignore_index=True)
        clean_df = clean_df.head(target_count).copy()
        clean_df["student_id"] = students_df["student_id"].values
        clean_df["course"] = students_df["course"].values

        connection.execute("DELETE FROM student_metrics")
        for _, row in clean_df.iterrows():
            _insert_metric_row(connection, row.to_dict())
        connection.commit()

    return refresh_predictions(random_state=random_state, retrain=True)


def send_teacher_message(
    teacher_id: str,
    title: str,
    message: str,
    student_id: str | None = None,
    actor_user_id: int | None = None,
) -> int:
    with get_connection() as connection:
        if student_id:
            target_students = [student_id]
        else:
            target_students = [
                row["student_id"]
                for row in connection.execute(
                    "SELECT student_id FROM students WHERE assigned_teacher_id = ? ORDER BY student_id",
                    (teacher_id,),
                ).fetchall()
            ]

        for target_student_id in target_students:
            connection.execute(
                """
                INSERT INTO teacher_messages (teacher_id, student_id, sender_role, title, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (teacher_id, target_student_id, "Teacher", title, message, now_iso()),
            )
        _log_activity(
            connection,
            actor_user_id,
            "send_teacher_message",
            "teacher",
            teacher_id,
            title.strip() or "Сообщение преподавателя",
            {"recipients_count": len(target_students), "student_id": student_id},
        )
        connection.commit()
    return len(target_students)


def send_student_message(student_id: str, title: str, message: str) -> tuple[bool, str]:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT assigned_teacher_id FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if row is None or not row["assigned_teacher_id"]:
            return False, "У студента пока нет назначенного преподавателя."
        connection.execute(
            """
            INSERT INTO teacher_messages (teacher_id, student_id, sender_role, title, message, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (row["assigned_teacher_id"], student_id, "Student", title, message, now_iso()),
        )
        connection.commit()
    return True, "Сообщение преподавателю отправлено."


def list_messages_for_user(user: dict[str, Any]) -> pd.DataFrame:
    with get_connection() as connection:
        if user["role"] == "Student":
            return pd.read_sql_query(
                """
                SELECT tm.created_at, tm.title, tm.message, tm.teacher_id, tm.sender_role, u.full_name AS teacher_name
                FROM teacher_messages tm
                JOIN teachers t ON t.teacher_id = tm.teacher_id
                JOIN users u ON u.id = t.user_id
                WHERE tm.student_id = ?
                ORDER BY tm.created_at DESC
                """,
                connection,
                params=[user["student_id"]],
            )

        if user["role"] == "Teacher":
            return pd.read_sql_query(
                """
                SELECT tm.created_at, tm.student_id, su.full_name AS student_name, tm.title, tm.message, tm.sender_role
                FROM teacher_messages tm
                JOIN students s ON s.student_id = tm.student_id
                JOIN users su ON su.id = s.user_id
                WHERE tm.teacher_id = ?
                ORDER BY tm.created_at DESC
                """,
                connection,
                params=[user["teacher_id"]],
            )

    return pd.DataFrame()


def record_teacher_feedback(
    teacher_id: str,
    student_id: str,
    activity_score: int,
    behavior_score: int,
    concern_level: int,
    observation_text: str,
    actor_user_id: int | None = None,
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO teacher_feedback (
                teacher_id, student_id, activity_score, behavior_score, concern_level, observation_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (teacher_id, student_id, activity_score, behavior_score, concern_level, observation_text.strip(), now_iso()),
        )
        _log_activity(
            connection,
            actor_user_id,
            "record_teacher_feedback",
            "student",
            student_id,
            student_id,
            {
                "activity_score": int(activity_score),
                "behavior_score": int(behavior_score),
                "concern_level": int(concern_level),
            },
        )
        connection.commit()


def list_teacher_feedback(teacher_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT tf.created_at, tf.student_id, u.full_name AS student_name, tf.activity_score, tf.behavior_score, tf.concern_level, tf.observation_text
            FROM teacher_feedback tf
            JOIN students s ON s.student_id = tf.student_id
            JOIN users u ON u.id = s.user_id
            WHERE tf.teacher_id = ?
            ORDER BY tf.created_at DESC
            """,
            connection,
            params=[teacher_id],
        )


def list_feedback_for_student(student_id: str, limit: int = 8) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            f"""
            SELECT
                tf.created_at,
                tf.activity_score,
                tf.behavior_score,
                tf.concern_level,
                tf.observation_text,
                teacher_user.full_name AS teacher_name
            FROM teacher_feedback tf
            JOIN teachers t ON t.teacher_id = tf.teacher_id
            JOIN users teacher_user ON teacher_user.id = t.user_id
            WHERE tf.student_id = ?
            ORDER BY tf.id DESC
            LIMIT {int(limit)}
            """,
            connection,
            params=[student_id],
        )


def record_student_checkin(
    student_id: str,
    energy_level: int,
    stress_level: int,
    mood_level: int,
    workload_level: int,
    burnout_test_score: int,
    fatigue_test_score: int,
    notes: str,
) -> None:
    week_label = f"Неделя {datetime.utcnow().isocalendar().week}"
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO student_checkins (
                student_id, week_label, energy_level, stress_level, mood_level, workload_level,
                burnout_test_score, fatigue_test_score, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                week_label,
                energy_level,
                stress_level,
                mood_level,
                workload_level,
                burnout_test_score,
                fatigue_test_score,
                notes.strip(),
                now_iso(),
            ),
        )
        connection.commit()


def get_student_checkins(student_id: str, limit: int = 8) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            f"""
            SELECT week_label, energy_level, stress_level, mood_level, workload_level,
                   burnout_test_score, fatigue_test_score, notes, created_at
            FROM student_checkins
            WHERE student_id = ?
            ORDER BY id DESC
            LIMIT {int(limit)}
            """,
            connection,
            params=[student_id],
        )


def get_assistant_conversation(student_id: str, limit: int = 20) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            f"""
            SELECT author_role, message, created_at
            FROM assistant_conversations
            WHERE student_id = ?
            ORDER BY id DESC
            LIMIT {int(limit)}
            """,
            connection,
            params=[student_id],
        ).sort_values("created_at")


def save_assistant_message(student_id: str, author_role: str, message: str) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO assistant_conversations (student_id, author_role, message, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (student_id, author_role, message.strip(), now_iso()),
        )
        connection.commit()


def clear_assistant_conversation(student_id: str) -> None:
    with get_connection() as connection:
        connection.execute("DELETE FROM assistant_conversations WHERE student_id = ?", (student_id,))
        connection.commit()


def record_student_assessment(student_id: str, test_code: str, answers: list[int]) -> dict[str, Any]:
    result = calculate_test_result(test_code, answers)
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO student_assessments (
                student_id, test_code, test_name, score, max_score, severity, answers_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                test_code,
                result["test_name"],
                result["score"],
                result["max_score"],
                result["severity"],
                json.dumps(answers, ensure_ascii=False),
                now_iso(),
            ),
        )
        connection.commit()
    return result


def list_student_assessments(student_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT test_code, test_name, score, max_score, severity, created_at
            FROM student_assessments
            WHERE student_id = ?
            ORDER BY id DESC
            """,
            connection,
            params=[student_id],
        )


def record_training_case_attempt(
    student_id: str,
    case_code: str,
    case_title: str,
    score: int,
    max_score: int,
    percent: float,
    answers: dict[str, str],
    details: list[dict[str, Any]],
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO training_case_attempts (
                student_id, case_code, case_title, score, max_score, percent,
                answers_json, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                case_code,
                case_title,
                int(score),
                int(max_score),
                float(percent),
                json.dumps(answers, ensure_ascii=False),
                json.dumps(details, ensure_ascii=False),
                now_iso(),
            ),
        )
        connection.commit()


def list_training_case_attempts(student_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                id,
                student_id,
                case_code,
                case_title,
                score,
                max_score,
                percent,
                answers_json,
                details_json,
                created_at
            FROM training_case_attempts
            WHERE student_id = ?
            ORDER BY id DESC
            """,
            connection,
            params=[student_id],
        )


def list_training_case_attempts_for_teacher(teacher_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                tca.id,
                tca.student_id,
                u.full_name AS student_name,
                s.group_name,
                tca.case_code,
                tca.case_title,
                tca.score,
                tca.max_score,
                tca.percent,
                tca.answers_json,
                tca.details_json,
                tca.created_at
            FROM training_case_attempts tca
            JOIN students s ON s.student_id = tca.student_id
            JOIN users u ON u.id = s.user_id
            WHERE s.assigned_teacher_id = ?
            ORDER BY tca.id DESC
            """,
            connection,
            params=[teacher_id],
        )


def list_training_case_attempts_all() -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                tca.id,
                tca.student_id,
                u.full_name AS student_name,
                s.group_name,
                tca.case_code,
                tca.case_title,
                tca.score,
                tca.max_score,
                tca.percent,
                tca.answers_json,
                tca.details_json,
                tca.created_at
            FROM training_case_attempts tca
            JOIN students s ON s.student_id = tca.student_id
            JOIN users u ON u.id = s.user_id
            ORDER BY tca.id DESC
            """,
            connection,
        )


def create_custom_test(
    teacher_id: str,
    title: str,
    topic: str,
    description: str,
    questions: list[dict[str, Any]],
    actor_user_id: int | None = None,
) -> int:
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO custom_tests (teacher_id, title, topic, description, is_active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (teacher_id, title.strip(), topic.strip(), description.strip(), now_iso()),
        )
        test_id = int(cursor.lastrowid)
        for order, question in enumerate(questions, start=1):
            connection.execute(
                """
                INSERT INTO custom_test_questions (
                    test_id, question_text, option_a, option_b, option_c, option_d,
                    correct_option, explanation, sort_order
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    test_id,
                    question["question_text"].strip(),
                    question["option_a"].strip(),
                    question["option_b"].strip(),
                    question["option_c"].strip(),
                    question["option_d"].strip(),
                    question["correct_option"].strip(),
                    question["explanation"].strip(),
                    order,
                ),
            )
        _log_activity(
            connection,
            actor_user_id,
            "create_custom_test",
            "teacher",
            teacher_id,
            title.strip(),
            {"topic": topic.strip(), "question_count": len(questions)},
        )
        connection.commit()
    return test_id


def set_custom_test_active(
    teacher_id: str,
    test_id: int,
    is_active: bool,
    actor_user_id: int | None = None,
) -> None:
    with get_connection() as connection:
        title_row = connection.execute(
            "SELECT title FROM custom_tests WHERE id = ? AND teacher_id = ?",
            (int(test_id), teacher_id),
        ).fetchone()
        connection.execute(
            """
            UPDATE custom_tests
            SET is_active = ?
            WHERE id = ? AND teacher_id = ?
            """,
            (1 if is_active else 0, int(test_id), teacher_id),
        )
        _log_activity(
            connection,
            actor_user_id,
            "set_custom_test_active",
            "teacher",
            teacher_id,
            title_row["title"] if title_row else f"Тест {int(test_id)}",
            {"test_id": int(test_id), "is_active": bool(is_active)},
        )
        connection.commit()


def list_custom_tests_for_teacher(teacher_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                ct.id,
                ct.title,
                ct.topic,
                ct.description,
                ct.is_active,
                ct.created_at,
                COUNT(DISTINCT ctq.id) AS question_count,
                COUNT(DISTINCT cta.id) AS attempts_count
            FROM custom_tests ct
            LEFT JOIN custom_test_questions ctq ON ctq.test_id = ct.id
            LEFT JOIN custom_test_attempts cta ON cta.test_id = ct.id
            WHERE ct.teacher_id = ?
            GROUP BY ct.id, ct.title, ct.topic, ct.description, ct.is_active, ct.created_at
            ORDER BY ct.id DESC
            """,
            connection,
            params=[teacher_id],
        )


def list_custom_tests_for_student(student_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                ct.id,
                ct.title,
                ct.topic,
                ct.description,
                ct.created_at,
                teacher_user.full_name AS teacher_name,
                COUNT(DISTINCT ctq.id) AS question_count
            FROM students s
            JOIN custom_tests ct ON ct.teacher_id = s.assigned_teacher_id AND ct.is_active = 1
            LEFT JOIN custom_test_questions ctq ON ctq.test_id = ct.id
            JOIN teachers t ON t.teacher_id = ct.teacher_id
            JOIN users teacher_user ON teacher_user.id = t.user_id
            WHERE s.student_id = ?
            GROUP BY ct.id, ct.title, ct.topic, ct.description, ct.created_at, teacher_user.full_name
            ORDER BY ct.id DESC
            """,
            connection,
            params=[student_id],
        )


def get_custom_test_with_questions(test_id: int) -> dict[str, Any] | None:
    with get_connection() as connection:
        header = connection.execute(
            """
            SELECT id, teacher_id, title, topic, description, is_active, created_at
            FROM custom_tests
            WHERE id = ?
            """,
            (int(test_id),),
        ).fetchone()
        if header is None:
            return None
        questions_df = pd.read_sql_query(
            """
            SELECT
                id,
                question_text,
                option_a,
                option_b,
                option_c,
                option_d,
                correct_option,
                explanation,
                sort_order
            FROM custom_test_questions
            WHERE test_id = ?
            ORDER BY sort_order ASC, id ASC
            """,
            connection,
            params=[int(test_id)],
        )
    return {
        "id": int(header["id"]),
        "teacher_id": header["teacher_id"],
        "title": header["title"],
        "topic": header["topic"],
        "description": header["description"],
        "is_active": bool(header["is_active"]),
        "created_at": header["created_at"],
        "questions": questions_df.to_dict("records"),
    }


def record_custom_test_attempt(
    test_id: int,
    student_id: str,
    score: int,
    max_score: int,
    percent: float,
    answers: dict[str, str],
    details: list[dict[str, Any]],
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO custom_test_attempts (
                test_id, student_id, score, max_score, percent,
                answers_json, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(test_id),
                student_id,
                int(score),
                int(max_score),
                float(percent),
                json.dumps(answers, ensure_ascii=False),
                json.dumps(details, ensure_ascii=False),
                now_iso(),
            ),
        )
        connection.commit()


def list_custom_test_attempts(student_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                cta.id,
                cta.test_id,
                ct.title AS test_title,
                ct.topic,
                cta.student_id,
                cta.score,
                cta.max_score,
                cta.percent,
                cta.answers_json,
                cta.details_json,
                cta.created_at
            FROM custom_test_attempts cta
            JOIN custom_tests ct ON ct.id = cta.test_id
            WHERE cta.student_id = ?
            ORDER BY cta.id DESC
            """,
            connection,
            params=[student_id],
        )


def list_custom_test_attempts_for_teacher(teacher_id: str) -> pd.DataFrame:
    with get_connection() as connection:
        return pd.read_sql_query(
            """
            SELECT
                cta.id,
                cta.test_id,
                ct.title AS test_title,
                ct.topic,
                cta.student_id,
                u.full_name AS student_name,
                s.group_name,
                cta.score,
                cta.max_score,
                cta.percent,
                cta.answers_json,
                cta.details_json,
                cta.created_at
            FROM custom_test_attempts cta
            JOIN custom_tests ct ON ct.id = cta.test_id
            JOIN students s ON s.student_id = cta.student_id
            JOIN users u ON u.id = s.user_id
            WHERE ct.teacher_id = ?
            ORDER BY cta.id DESC
            """,
            connection,
            params=[teacher_id],
        )
