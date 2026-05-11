from __future__ import annotations

import json
import os
from typing import Iterable
from urllib import error, request


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
API_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/responses")


def assistant_is_configured(api_key: str | None = None) -> bool:
    return bool(api_key or os.getenv("OPENAI_API_KEY"))


def generate_pi_assistant_reply(
    user_message: str,
    student_context: dict,
    history: list[dict] | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, bool]:
    if assistant_is_configured(api_key):
        try:
            return _call_openai_assistant(user_message, student_context, history or [], api_key=api_key, model=model), True
        except Exception:
            return build_pi_assistant_response(user_message, student_context), False
    return build_pi_assistant_response(user_message, student_context), False


def _call_openai_assistant(
    user_message: str,
    student_context: dict,
    history: list[dict],
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    system_prompt = _build_system_prompt(student_context)
    transcript_lines: list[str] = []
    for item in history[-8:]:
        role = "Студент" if item.get("author_role") == "student" else "Ассистент"
        transcript_lines.append(f"{role}: {item.get('message', '')}")

    transcript = "\n".join(transcript_lines)
    user_prompt = (
        f"Контекст переписки:\n{transcript or 'История пока пустая.'}\n\n"
        f"Новое сообщение студента:\n{user_message}\n\n"
        "Ответь по-русски. Ответ должен быть человечным, конкретным и полезным. "
        "Если видишь признаки сильного выгорания или перегрузки, мягко советуй обратиться к преподавателю."
    )

    payload = {
        "model": model or DEFAULT_MODEL,
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "input_text", "text": user_prompt}]},
        ],
        "temperature": 0.7,
    }

    req = request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=45) as response:
            body = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenAI API error: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Network error while calling OpenAI API: {exc}") from exc

    output_text = body.get("output_text")
    if output_text:
        return output_text.strip()

    for item in body.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                return text.strip()

    raise RuntimeError("OpenAI API returned no text response.")


def _build_system_prompt(student_context: dict) -> str:
    teacher_name = student_context.get("teacher_name") or "преподаватель пока не назначен"
    return (
        "Ты AI-ассистент образовательной платформы. "
        "Помогаешь студенту справиться с учебной перегрузкой, выгоранием, тревогой, нехваткой времени и сложными предметами. "
        "Не изображай врача и не ставь медицинских диагнозов. "
        "Отвечай тепло, но без воды. "
        "Строй ответ вокруг 3-6 конкретных шагов. "
        "Если состояние похоже на сильное выгорание или потерю контроля, рекомендуй студенту написать преподавателю.\n\n"
        f"Контекст студента:\n"
        f"- ФИО: {student_context.get('student_name', 'не указано')}\n"
        f"- Учреждение: {student_context.get('institution_name', 'не указано')}\n"
        f"- Группа: {student_context.get('group_name', 'не указано')}\n"
        f"- Преподаватель: {teacher_name}\n"
        f"- Общий риск: {float(student_context.get('ai_risk_score', 0)):.1f}\n"
        f"- Риск выгорания: {float(student_context.get('burnout_probability', 0)) * 100:.1f}%\n"
        f"- Диагностическая сводка: {student_context.get('diagnostic_summary', 'нет данных')}"
    )


def build_pi_assistant_response(user_message: str, student_context: dict) -> str:
    message = user_message.lower().strip()
    risk_score = float(student_context.get("ai_risk_score", 0))
    burnout = float(student_context.get("burnout_probability", 0)) * 100
    teacher_name = student_context.get("teacher_name") or "вашему преподавателю"

    parts: list[str] = []
    parts.append("Я вижу вашу ситуацию и попробую помочь коротким понятным планом.")

    matched_blocks = list(_collect_blocks(message))
    if matched_blocks:
        parts.extend(matched_blocks)
    else:
        parts.append(
            "1. Опишите, что сейчас тяжелее всего: усталость, тревога, нехватка времени или сложный предмет.\n"
            "2. Выберите один самый проблемный участок на ближайшие 2-3 дня.\n"
            "3. Сведите задачу к маленькому шагу, который можно сделать за 20-30 минут."
        )

    if risk_score >= 70 or burnout >= 70:
        parts.append(
            f"По вашему профилю риск сейчас повышен: общий риск {risk_score:.1f} балла, риск выгорания {burnout:.0f}%. "
            f"Лучше не оставаться с этим одному и написать {teacher_name} через раздел сообщений."
        )
    else:
        parts.append(
            f"По текущему профилю общий риск {risk_score:.1f} балла. Ситуацию лучше стабилизировать заранее, пока она не перешла в острую фазу."
        )

    parts.append("Если хотите, напишите одним сообщением, что именно происходит сейчас, и я помогу составить более точный план на неделю.")
    return "\n\n".join(parts)


def _collect_blocks(message: str) -> Iterable[str]:
    if any(token in message for token in ["выгора", "устал", "сил нет", "перегруз", "эмоционально тяжело"]):
        yield (
            "Если чувствуете выгорание:\n"
            "1. На ближайшие 24 часа уберите одну необязательную задачу.\n"
            "2. Разбейте учебу на короткие сессии по 25 минут с паузой 5 минут.\n"
            "3. Зафиксируйте сон, питание и хотя бы один спокойный промежуток без учебы сегодня."
        )

    if any(token in message for token in ["время", "не успева", "распределять", "тайм", "дедлайн"]):
        yield (
            "Если проблема во времени:\n"
            "1. Выпишите все задачи на неделю.\n"
            "2. Отметьте только три обязательные задачи на ближайшие два дня.\n"
            "3. Начинайте с самой короткой, чтобы вернуть ощущение контроля."
        )

    if any(token in message for token in ["сложно", "не понимаю", "трудно дается", "предмет", "объясни"]):
        yield (
            "Если тяжело дается предмет:\n"
            "1. Не пытайтесь закрыть всю тему сразу.\n"
            "2. Найдите один конкретный вопрос, который непонятен.\n"
            "3. Подготовьте его для преподавателя и попросите короткое пояснение или пример."
        )

    if any(token in message for token in ["трев", "страш", "паник", "пережива"]):
        yield (
            "Если мешает тревога:\n"
            "1. Сначала вернитесь к телу: медленный вдох на 4 счета и выдох на 6 счетов, 5 раз.\n"
            "2. Затем выпишите, что вы контролируете прямо сегодня.\n"
            "3. Оставьте только одно действие, которое реально можно сделать сейчас."
        )
