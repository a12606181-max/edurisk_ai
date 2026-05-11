from __future__ import annotations

import pandas as pd

from src.explainability import top_global_features


def build_portfolio_kpis(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "students_total": 0.0,
            "avg_risk_score": 0.0,
            "high_risk_share": 0.0,
            "critical_count": 0.0,
            "avg_attendance": 0.0,
            "avg_gpa": 0.0,
            "engagement_alerts": 0.0,
            "urgent_interventions": 0.0,
        }

    return {
        "students_total": float(len(df)),
        "avg_risk_score": float(df["ai_risk_score"].mean()),
        "high_risk_share": float(df["ai_risk_group"].isin(["High Risk", "Critical Risk"]).mean() * 100),
        "critical_count": float((df["ai_risk_group"] == "Critical Risk").sum()),
        "avg_attendance": float(df["attendance_rate"].mean()),
        "avg_gpa": float(df["average_grade"].mean()),
        "engagement_alerts": float(df["engagement_risk_group"].isin(["High Risk", "Critical Risk"]).sum()),
        "urgent_interventions": float(
            df["intervention_priority"].isin(["P1: Немедленная поддержка", "P2: Срочное сопровождение"]).sum()
        ),
    }


def build_course_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["course", "students", "avg_risk_score", "high_risk_share", "critical_share", "avg_attendance", "avg_gpa", "avg_engagement"])

    group_column = "course" if "course" in df.columns else "profile_course"
    summary = (
        df.groupby(group_column, as_index=False)
        .agg(
            students=("student_id", "count"),
            avg_risk_score=("ai_risk_score", "mean"),
            high_risk_share=("ai_risk_group", lambda values: values.isin(["High Risk", "Critical Risk"]).mean() * 100),
            critical_share=("ai_risk_group", lambda values: (values == "Critical Risk").mean() * 100),
            avg_attendance=("attendance_rate", "mean"),
            avg_gpa=("average_grade", "mean"),
            avg_engagement=("engagement_score", "mean"),
        )
        .sort_values("avg_risk_score", ascending=False)
        .reset_index(drop=True)
    )
    summary = summary.rename(columns={group_column: "course"})
    numeric_columns = ["avg_risk_score", "high_risk_share", "critical_share", "avg_attendance", "avg_gpa", "avg_engagement"]
    summary[numeric_columns] = summary[numeric_columns].round(2)
    return summary


def build_intervention_queue(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    display_columns = [
        "student_id",
        "student_name",
        "group_name",
        "course",
        "ai_risk_score",
        "ai_risk_group",
        "engagement_risk_group",
        "intervention_priority",
        "support_urgency_days",
        "attendance_rate",
        "missed_deadlines",
        "inactive_days",
    ]

    available_columns = [column for column in display_columns if column in df.columns]
    return (
        df.sort_values(
            ["support_urgency_days", "ai_risk_score", "dropout_probability", "inactive_days"],
            ascending=[True, False, False, False],
        )[available_columns]
        .head(top_n)
        .reset_index(drop=True)
    )


def build_data_quality_report(df: pd.DataFrame) -> dict[str, float]:
    return {
        "rows": float(len(df)),
        "duplicate_student_ids": float(df["student_id"].duplicated().sum()) if "student_id" in df.columns else 0.0,
        "missing_values": float(df.isna().sum().sum()),
        "high_risk_share": float(df["ai_risk_group"].isin(["High Risk", "Critical Risk"]).mean() * 100) if "ai_risk_group" in df.columns and not df.empty else 0.0,
    }


def build_demo_insights(df: pd.DataFrame, bundle: dict) -> list[str]:
    if df.empty:
        return ["В системе пока нет студентов.", "Загрузите или сгенерируйте данные.", "После этого платформа рассчитает риск-профили."]

    high_risk_share = df["ai_risk_group"].isin(["High Risk", "Critical Risk"]).mean() * 100
    top_features = ", ".join(name.replace("_", " ") for name in top_global_features(bundle, 3).index)
    urgent_count = int(df["intervention_priority"].isin(["P1: Немедленная поддержка", "P2: Срочное сопровождение"]).sum())
    return [
        f"{high_risk_share:.1f}% студентов находятся в зоне высокого или критического риска.",
        f"Главные факторы риска: {top_features}.",
        f"Система позволяет заранее выявлять студентов, которым нужна поддержка: {urgent_count} кейсов уже требуют срочной реакции.",
    ]


def build_system_insights(df: pd.DataFrame, bundle: dict) -> list[str]:
    if df.empty:
        return []

    burnout_share = float((df["burnout_probability"] >= 0.65).mean() * 100)
    top_feature = top_global_features(bundle, 1).index[0].replace("_", " ")
    low_attendance_risk = df.loc[df["attendance_rate"] < 60, "dropout_probability"].mean() if (df["attendance_rate"] < 60).any() else 0.0
    normal_attendance_risk = df.loc[df["attendance_rate"] >= 60, "dropout_probability"].mean() if (df["attendance_rate"] >= 60).any() else 0.01
    risk_ratio = low_attendance_risk / max(normal_attendance_risk, 0.01)

    weakest_group_row = (
        df.groupby("group_name", as_index=False)["engagement_score"]
        .mean()
        .sort_values("engagement_score", ascending=True)
        .head(1)
    )
    weakest_group = weakest_group_row.iloc[0]["group_name"] if not weakest_group_row.empty else "n/a"

    return [
        f"У {burnout_share:.0f}% студентов наблюдается высокий риск выгорания.",
        f"Главный фактор риска по модели: {top_feature}.",
        f"Студенты с attendance < 60% имеют примерно в {risk_ratio:.1f} раза выше риск отчисления.",
        f"Группа {weakest_group} показывает наиболее слабую вовлечённость в текущем контуре.",
    ]


def build_teacher_insights(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["У преподавателя пока нет закреплённых студентов."]

    high_risk_share = df["ai_risk_group"].isin(["High Risk", "Critical Risk"]).mean() * 100
    low_lms_count = int((df["lms_activity"] < 50).sum())
    group_row = (
        df.groupby("group_name", as_index=False)["attendance_rate"]
        .mean()
        .sort_values("attendance_rate", ascending=True)
        .head(1)
    )
    weakest_group = group_row.iloc[0]["group_name"] if not group_row.empty else "n/a"

    return [
        f"В зоне высокого или критического риска находится {high_risk_share:.1f}% студентов преподавателя.",
        f"У {low_lms_count} студентов зафиксирована низкая активность на платформе.",
        f"Наиболее уязвимая группа по посещаемости: {weakest_group}.",
    ]
