from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMNS

TARGET_NAME_MAP = {
    "dropout_risk_label": "Риск отчисления",
    "burnout_risk_label": "Риск выгорания",
    "fail_subject_label": "Риск провала дисциплины",
}

PROBABILITY_COLUMN_MAP = {
    "dropout_risk_label": "dropout_probability",
    "burnout_risk_label": "burnout_probability",
    "fail_subject_label": "fail_subject_probability",
}


def _build_estimators(random_state: int) -> dict[str, object]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=280,
            max_depth=9,
            min_samples_leaf=3,
            random_state=random_state,
            class_weight="balanced",
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.06,
            max_depth=3,
            random_state=random_state,
        ),
    }


def _extract_feature_importance(model: object, feature_names: list[str]) -> pd.Series:
    trained_model = model.named_steps["model"] if isinstance(model, Pipeline) else model
    if hasattr(trained_model, "feature_importances_"):
        values = trained_model.feature_importances_
    elif hasattr(trained_model, "coef_"):
        values = np.abs(trained_model.coef_[0])
    else:
        values = np.zeros(len(feature_names))

    importance = pd.Series(values, index=feature_names, dtype=float)
    total = float(importance.sum())
    if total > 0:
        importance = importance / total
    return importance.sort_values(ascending=False)


def _evaluate_classifier(model: object, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }


def train_all_models(df: pd.DataFrame, random_state: int = 42, model_path: str | Path | None = None) -> dict:
    models_by_target: dict[str, dict] = {}
    feature_means = df[FEATURE_COLUMNS].mean().to_dict()
    feature_stds = df[FEATURE_COLUMNS].std().replace(0, 1).fillna(1).to_dict()

    for target in TARGET_COLUMNS:
        x = df[FEATURE_COLUMNS]
        y = df[target].astype(int)
        estimators = _build_estimators(random_state)
        stratify_target = y if y.nunique() > 1 and y.value_counts().min() > 1 else None
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=random_state,
            stratify=stratify_target,
        )

        target_results: dict[str, dict] = {}
        best_model_name = ""
        best_rank = (-1.0, -1.0, -1.0)

        for model_name, estimator in estimators.items():
            candidate_model = clone(estimator)
            candidate_model.fit(x_train, y_train)
            metrics = _evaluate_classifier(candidate_model, x_test, y_test)
            target_results[model_name] = {
                "metrics": metrics,
                "confusion_matrix": metrics["confusion_matrix"],
                "feature_importance": _extract_feature_importance(candidate_model, FEATURE_COLUMNS).to_dict(),
            }

            rank = (metrics["f1_score"], metrics["recall"], metrics["accuracy"])
            if rank > best_rank:
                best_rank = rank
                best_model_name = model_name

        production_model = clone(estimators[best_model_name])
        production_model.fit(x, y)

        models_by_target[target] = {
            "target_name": TARGET_NAME_MAP[target],
            "best_model_name": best_model_name,
            "production_model": production_model,
            "feature_importance": _extract_feature_importance(production_model, FEATURE_COLUMNS).to_dict(),
            "all_models": target_results,
            "positive_rate": float(y.mean()),
        }

    model_bundle = {
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "feature_statistics": {"mean": feature_means, "std": feature_stds},
        "models_by_target": models_by_target,
    }

    if model_path is not None:
        save_model_bundle(model_bundle, model_path)

    return model_bundle


def predict_target_probabilities(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    predictions = pd.DataFrame({"student_id": df["student_id"]})
    x = df[bundle["feature_columns"]]
    for target, model_meta in bundle["models_by_target"].items():
        model = model_meta["production_model"]
        probabilities = model.predict_proba(x)[:, 1]
        predictions[PROBABILITY_COLUMN_MAP[target]] = np.round(probabilities, 4)
        predictions[f"{target}_prediction"] = (probabilities >= 0.5).astype(int)
    return predictions


def compare_models_table(bundle: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for target, target_meta in bundle["models_by_target"].items():
        for model_name, model_payload in target_meta["all_models"].items():
            metrics = model_payload["metrics"]
            rows.append(
                {
                    "target": target,
                    "target_name": target_meta["target_name"],
                    "model_name": model_name,
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "roc_auc": metrics["roc_auc"],
                    "is_best": model_name == target_meta["best_model_name"],
                }
            )
    return pd.DataFrame(rows)


def save_model_bundle(bundle: dict, path: str | Path) -> Path:
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(bundle, model_file)
    return model_path


def load_model_bundle(path: str | Path) -> dict:
    with Path(path).open("rb") as model_file:
        return pickle.load(model_file)
