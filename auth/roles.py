from __future__ import annotations

ADMIN = "Admin"
TEACHER = "Teacher"
STUDENT = "Student"

SYSTEM_OVERVIEW = "Обзор системы"
AI_ANALYTICS = "ИИ-аналитика"
STUDENT_PROFILE = "Профиль студента"
TRAINING_SIMULATOR = "Учебный тренажёр"
RECOMMENDATION_CENTER = "Центр рекомендаций"
USER_MANAGEMENT = "Пользователи"
MY_GROUP = "Моя группа"
MY_DASHBOARD = "Мой кабинет"
MY_ANALYTICS = "Моя аналитика"

ROLE_PAGES = {
    ADMIN: [
        SYSTEM_OVERVIEW,
        AI_ANALYTICS,
        STUDENT_PROFILE,
        TRAINING_SIMULATOR,
        RECOMMENDATION_CENTER,
        USER_MANAGEMENT,
    ],
    TEACHER: [
        MY_GROUP,
        AI_ANALYTICS,
        STUDENT_PROFILE,
        TRAINING_SIMULATOR,
        RECOMMENDATION_CENTER,
    ],
    STUDENT: [
        MY_DASHBOARD,
        MY_ANALYTICS,
        TRAINING_SIMULATOR,
    ],
}


def get_pages_for_role(role: str) -> list[str]:
    return ROLE_PAGES.get(role, [])


def has_role(user: dict | None, *roles: str) -> bool:
    return bool(user and user.get("role") in roles)
