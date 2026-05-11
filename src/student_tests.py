from __future__ import annotations

from typing import Any

TEST_DEFINITIONS = {
    "burnout": {
        "name": "Тест на учебное выгорание",
        "short_name": "Выгорание",
        "questions": [
            "Часто чувствую опустошение после учёбы.",
            "Мне трудно заставить себя начать учебные задачи.",
            "Я ощущаю, что сил на учёбу почти не осталось.",
            "Меня раздражают даже обычные учебные обязанности.",
            "Мне кажется, что я перегружен(а) и не восстанавливаюсь.",
        ],
        "recommendations": [
            "Снизить нагрузку на ближайшие 3-5 дней и выделить время на восстановление.",
            "Обсудить с преподавателем наиболее тяжёлые предметы и сроки.",
            "Убрать из расписания хотя бы одну необязательную задачу на этой неделе.",
        ],
    },
    "stress": {
        "name": "Тест на академический стресс",
        "short_name": "Стресс",
        "questions": [
            "Я часто переживаю из-за учёбы даже вне занятий.",
            "Мысли о дедлайнах мешают мне сосредоточиться.",
            "Я чувствую сильное напряжение перед учебными задачами.",
            "Из-за учёбы мне трудно расслабиться.",
            "Я испытываю тревогу, что не справлюсь.",
        ],
        "recommendations": [
            "Сократить количество одновременных задач и выделить 1-2 приоритетных.",
            "Разбить учебную неделю на короткие блоки с перерывами.",
            "Если тревога держится несколько дней, написать преподавателю и попросить поддержку.",
        ],
    },
    "time_management": {
        "name": "Тест на управление временем",
        "short_name": "Время",
        "questions": [
            "Мне сложно планировать учебную неделю.",
            "Я часто откладываю важные задания на последний момент.",
            "Я не успеваю выполнить запланированное.",
            "Мне трудно распределять нагрузку по дням.",
            "Из-за нехватки времени я бросаю задачи незавершёнными.",
        ],
        "recommendations": [
            "Составить короткий план на 2-3 дня с тремя главными задачами.",
            "Начинать с самой короткой и понятной учебной задачи.",
            "Делить большие задания на этапы по 20-30 минут.",
        ],
    },
    "motivation": {
        "name": "Тест на учебную мотивацию",
        "short_name": "Мотивация",
        "questions": [
            "Мне стало труднее видеть смысл в учёбе.",
            "Я теряю интерес к занятиям и заданиям.",
            "Мне сложно поддерживать учебный ритм без внешнего давления.",
            "Я часто думаю, что мои усилия ничего не меняют.",
            "Я выполняю задания скорее по инерции, чем с желанием.",
        ],
        "recommendations": [
            "Выбрать одну ближайшую учебную цель с понятным результатом.",
            "Связать задания с конкретным предметом или навыком, который сейчас важен.",
            "Попросить преподавателя помочь определить, с чего лучше начать восстановление мотивации.",
        ],
    },
    "adaptation": {
        "name": "Тест на адаптацию к учебной среде",
        "short_name": "Адаптация",
        "questions": [
            "Мне трудно привыкнуть к требованиям учёбы.",
            "Я чувствую себя неуверенно в учебной группе.",
            "Мне сложно обращаться за помощью, когда она нужна.",
            "Я не всегда понимаю, как лучше организовать учебный процесс.",
            "Я часто чувствую, что не успеваю встроиться в общий ритм.",
        ],
        "recommendations": [
            "Попросить преподавателя коротко объяснить, на чём сейчас лучше сосредоточиться.",
            "Фиксировать один понятный учебный шаг на каждый день.",
            "Если сложно влиться в группу, чаще задавать уточняющие вопросы по заданиям и срокам.",
        ],
    },
}

LIKERT_OPTIONS = {
    0: "Совсем не похоже на меня",
    1: "Скорее нет",
    2: "Иногда похоже",
    3: "Часто похоже",
    4: "Очень похоже",
}


def list_test_labels() -> list[str]:
    return [f"{payload['name']} ({code})" for code, payload in TEST_DEFINITIONS.items()]


def get_test_definition(test_code: str) -> dict[str, Any]:
    return TEST_DEFINITIONS[test_code]


def calculate_test_result(test_code: str, answers: list[int]) -> dict[str, Any]:
    definition = get_test_definition(test_code)
    score = int(sum(answers))
    max_score = len(answers) * 4
    ratio = score / max_score if max_score else 0.0
    if ratio >= 0.75:
        severity = "Высокий"
    elif ratio >= 0.5:
        severity = "Средний"
    else:
        severity = "Низкий"
    return {
        "test_code": test_code,
        "test_name": definition["name"],
        "short_name": definition["short_name"],
        "score": score,
        "max_score": max_score,
        "severity": severity,
        "recommendations": definition["recommendations"],
    }


def assessment_delta_from_row(row: Any) -> tuple[float, list[str], list[str]]:
    deltas = {
        "burnout": 0.65,
        "stress": 0.55,
        "time_management": 0.45,
        "motivation": 0.50,
        "adaptation": 0.35,
    }
    total_delta = 0.0
    signals: list[str] = []
    recommendation_pool: list[str] = []

    for code, weight in deltas.items():
        score = float(row.get(f"{code}_test_score", 0))
        max_score = float(row.get(f"{code}_test_max_score", 20) or 20)
        ratio = score / max_score if max_score else 0.0
        if ratio <= 0:
            continue
        total_delta += ratio * 12 * weight
        if ratio >= 0.75:
            signals.append(f"высокий результат по тесту «{TEST_DEFINITIONS[code]['short_name']}»")
            recommendation_pool.extend(TEST_DEFINITIONS[code]["recommendations"][:2])
        elif ratio >= 0.5:
            signals.append(f"умеренный сигнал по тесту «{TEST_DEFINITIONS[code]['short_name']}»")
            recommendation_pool.extend(TEST_DEFINITIONS[code]["recommendations"][:1])

    unique_recommendations: list[str] = []
    seen = set()
    for item in recommendation_pool:
        if item not in seen:
            unique_recommendations.append(item)
            seen.add(item)
    return round(total_delta, 1), signals, unique_recommendations
