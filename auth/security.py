from __future__ import annotations

import re

from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return pwd_context.verify(password, password_hash)


def validate_password_strength(password: str) -> list[str]:
    issues: list[str] = []
    if len(password) < 8:
        issues.append("Пароль должен содержать минимум 8 символов.")
    if not any(char.isupper() for char in password):
        issues.append("Добавьте хотя бы одну заглавную букву.")
    if not any(char.islower() for char in password):
        issues.append("Добавьте хотя бы одну строчную букву.")
    if not any(char.isdigit() for char in password):
        issues.append("Добавьте хотя бы одну цифру.")
    return issues


def validate_email(email: str) -> bool:
    pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
    return re.match(pattern, normalize_email(email)) is not None
