from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.data_generator import COLUMN_BOUNDS, INTEGER_COLUMNS
from src.explainability import top_global_features
from src.model_training import compare_models_table, predict_target_probabilities
from src.preprocessing import DISPLAY_LABELS, FEATURE_COLUMNS, TARGET_COLUMNS
from src.risk_scoring import assign_intervention_priority, assign_risk_group, calculate_ai_risk_scores, priority_to_sla


def build_research_snapshot(bundle: dict, df: pd.DataFrame) -> dict:
    comparison_df = compare_models_table(bundle)
    best_models = comparison_df.loc[comparison_df["is_best"]].copy()
    top_features = top_global_features(bundle, top_n=7)

    return {
        "comparison_df": comparison_df,
        "best_models_df": best_models,
        "top_features": top_features,
        "student_count": int(len(df)),
        "group_count": int(df["group_name"].nunique()) if "group_name" in df.columns else 0,
        "feature_count": len(FEATURE_COLUMNS),
        "target_count": len(TARGET_COLUMNS),
        "average_best_f1": float(best_models["f1_score"].mean()) if not best_models.empty else 0.0,
        "average_best_roc_auc": float(best_models["roc_auc"].mean()) if not best_models.empty else 0.0,
        "critical_share": float(df["ai_risk_group"].eq("Критический риск").mean() * 100) if "ai_risk_group" in df.columns else 0.0,
    }


def simulate_student_scenario(student_row: pd.Series, bundle: dict, overrides: dict[str, float]) -> pd.Series:
    scenario_values = {feature: _normalize_feature_value(feature, float(student_row.get(feature, 0))) for feature in FEATURE_COLUMNS}
    for feature, value in overrides.items():
        if feature in scenario_values:
            scenario_values[feature] = _normalize_feature_value(feature, value)

    scenario_df = pd.DataFrame([{"student_id": student_row["student_id"], **scenario_values}])
    predictions = predict_target_probabilities(scenario_df, bundle)
    scenario_result = calculate_ai_risk_scores(scenario_df, predictions).iloc[0].copy()

    base_ai_score = float(student_row.get("base_ai_risk_score", student_row.get("ai_risk_score", 0)))
    base_burnout = float(student_row.get("base_burnout_probability", student_row.get("burnout_probability", 0)))
    base_dropout = float(student_row.get("base_dropout_probability", student_row.get("dropout_probability", 0)))
    base_fail = float(student_row.get("base_fail_subject_probability", student_row.get("fail_subject_probability", 0)))

    ai_offset = float(student_row.get("ai_risk_score", 0)) - base_ai_score
    burnout_offset = float(student_row.get("burnout_probability", 0)) - base_burnout
    dropout_offset = float(student_row.get("dropout_probability", 0)) - base_dropout
    fail_offset = float(student_row.get("fail_subject_probability", 0)) - base_fail

    scenario_result["ai_risk_score"] = round(_clip(float(scenario_result["ai_risk_score"]) + ai_offset, 0.0, 100.0), 1)
    scenario_result["burnout_probability"] = round(
        _clip(float(scenario_result["burnout_probability"]) + burnout_offset, 0.0, 1.0),
        4,
    )
    scenario_result["dropout_probability"] = round(
        _clip(float(scenario_result["dropout_probability"]) + dropout_offset, 0.0, 1.0),
        4,
    )
    scenario_result["fail_subject_probability"] = round(
        _clip(float(scenario_result["fail_subject_probability"]) + fail_offset, 0.0, 1.0),
        4,
    )
    scenario_result["ai_risk_group"] = assign_risk_group(float(scenario_result["ai_risk_score"]))
    scenario_result["intervention_priority"] = assign_intervention_priority(
        float(scenario_result["ai_risk_score"]),
        float(scenario_result["dropout_probability"]),
        float(scenario_result["burnout_probability"]),
    )
    scenario_result["support_urgency_days"] = priority_to_sla(str(scenario_result["intervention_priority"]))

    for feature, value in scenario_values.items():
        scenario_result[feature] = value

    return scenario_result


def build_student_report_markdown(student: pd.Series, recommendations_df: pd.DataFrame, explanation: dict) -> str:
    lines = [
        f"# Аналитический отчёт по студенту {student.get('student_name', student.get('student_id', ''))}",
        "",
        f"Дата формирования: {datetime.now().strftime('%d.%m.%Y %H:%M')}",
        "",
        "## Краткий профиль",
        f"- ID: {student.get('student_id', '-')}",
        f"- Группа: {student.get('group_name', '-')}",
        f"- Учреждение: {student.get('institution_name', '-')}",
        f"- Общий индекс риска: {float(student.get('ai_risk_score', 0)):.1f}",
        f"- Риск выгорания: {float(student.get('burnout_probability', 0)) * 100:.1f}%",
        f"- Риск отчисления: {float(student.get('dropout_probability', 0)) * 100:.1f}%",
        f"- Риск провала дисциплины: {float(student.get('fail_subject_probability', 0)) * 100:.1f}%",
        f"- Приоритет поддержки: {student.get('intervention_priority', '-')}",
        "",
        "## Диагностическая сводка",
        str(student.get("diagnostic_summary", explanation.get("narrative", "Нет данных."))),
        "",
        "## Ключевые факторы риска",
    ]

    factors = explanation.get("top_factors", [])
    if factors:
        for index, factor in enumerate(factors, start=1):
            lines.append(
                f"{index}. {factor.get('label', factor.get('feature', 'Фактор'))}: "
                f"{factor.get('student_value', '-')}, влияние {factor.get('impact_score', '-')}."
            )
    else:
        lines.append("1. Значимых факторов риска не выявлено.")

    lines.extend(["", "## Сильные стороны"])
    protective_factors = explanation.get("protective_factors", [])
    if protective_factors:
        for index, factor in enumerate(protective_factors, start=1):
            lines.append(f"{index}. {factor.get('label', factor.get('feature', 'Фактор'))}: защитный вклад {factor.get('impact_score', '-')}.")
    else:
        lines.append("1. Защитные факторы пока выражены слабо.")

    lines.extend(["", "## Рекомендации"])
    if recommendations_df.empty:
        lines.append("1. Персональные рекомендации пока не сформированы.")
    else:
        for _, row in recommendations_df.head(8).iterrows():
            lines.append(f"{int(row['recommendation_rank'])}. {row['recommendation_text']}")

    lines.extend(
        [
            "",
            "## Ограничения интерпретации",
            "1. Оценка построена на цифровом следе, учебных метриках и дополнительных сигналах, а не заменяет решение преподавателя или психолога.",
            "2. Если используются синтетические данные, выводы следует рассматривать как демонстрацию аналитического подхода и сценария применения.",
        ]
    )
    return "\n".join(lines)


def build_research_summary_markdown(snapshot: dict) -> str:
    best_models_df = snapshot["best_models_df"]
    lines = [
        "# Исследовательская сводка EduRisk AI",
        "",
        "## Данные и постановка задачи",
        f"- Количество студентов в наборе: {snapshot['student_count']}",
        f"- Количество учебных групп: {snapshot['group_count']}",
        f"- Количество признаков: {snapshot['feature_count']}",
        f"- Количество прогнозируемых рисков: {snapshot['target_count']}",
        "",
        "## Качество моделей",
        f"- Средняя F1-мера лучших моделей: {snapshot['average_best_f1']:.3f}",
        f"- Средний ROC-AUC лучших моделей: {snapshot['average_best_roc_auc']:.3f}",
        "",
        "## Лучшие модели по задачам",
    ]
    for _, row in best_models_df.iterrows():
        lines.append(
            f"- {row['target_name']}: {row['model_name']} "
            f"(F1={row['f1_score']:.3f}, recall={row['recall']:.3f}, ROC-AUC={row['roc_auc']:.3f})"
        )

    lines.extend(["", "## Наиболее значимые факторы"])
    for feature, value in snapshot["top_features"].items():
        lines.append(f"- {DISPLAY_LABELS.get(feature, feature)}: важность {value:.3f}")

    lines.extend(
        [
            "",
            "## Практическая ценность",
            "- Система помогает заранее выделять студентов группы риска и переводить работу преподавателя из реактивной в проактивную.",
            "- Аналитика сопровождается интерпретацией факторов и персональными рекомендациями, поэтому подходит для управленческих решений и сопровождения студента.",
            "",
            "## Ограничения",
            "- Для конкурсной и исследовательской подачи желательно отдельно отмечать, используются ли синтетические или реальные обезличенные данные.",
            "- Следующий шаг для развития проекта: пилот на реальных данных и сравнение динамики до и после интервенций.",
        ]
    )
    return "\n".join(lines)


def _normalize_feature_value(feature: str, value: float) -> float:
    lower, upper = COLUMN_BOUNDS.get(feature, (value, value))
    normalized = _clip(float(value), float(lower), float(upper))
    if feature in INTEGER_COLUMNS:
        return int(round(normalized))
    return round(normalized, 2)


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))
