"""Evaluate fraud models with imbalance-aware and cost-aware metrics."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)
from xgboost import XGBClassifier

from feature_engineering import MODEL_FEATURES, TARGET
from utils import configure_logging, save_json

LOGGER = logging.getLogger(__name__)


def choose_threshold(y_true, probabilities, false_negative_cost: float = 25.0, false_positive_cost: float = 1.0) -> tuple[float, pd.DataFrame]:
    """Select the validation threshold with the lowest weighted error cost."""
    thresholds = np.unique(np.r_[np.linspace(0.01, 0.99, 199), probabilities])
    rows = []
    for threshold in thresholds:
        prediction = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        cost = false_negative_cost * fn + false_positive_cost * fp
        rows.append({"threshold": float(threshold), "cost": float(cost), "precision": precision, "recall": recall, "fp": int(fp), "fn": int(fn)})
    table = pd.DataFrame(rows).sort_values(["cost", "threshold"])
    return float(table.iloc[0]["threshold"]), table.sort_values("threshold").reset_index(drop=True)


def calculate_metrics(y_true, probabilities, threshold: float) -> tuple[dict, np.ndarray]:
    """Calculate operational fraud-detection metrics at a fixed threshold."""
    prediction = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "matthews_correlation": float(matthews_corrcoef(y_true, prediction)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else 0.0,
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }
    return metrics, np.array([[tn, fp], [fn, tp]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()
    configure_logging()
    models = Path(args.models_dir)
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    baseline = joblib.load(models / "baseline_logistic_regression.joblib")
    advanced = XGBClassifier(); advanced.load_model(models / "advanced_xgboost.json")
    partitions = joblib.load(models / "evaluation_partitions.joblib")
    validation, test = partitions["validation"], partitions["test"]

    results = []
    threshold_payload = {}
    for name, model in [("Logistic Regression", baseline), ("XGBoost", advanced)]:
        validation_prob = model.predict_proba(validation[MODEL_FEATURES])[:, 1]
        threshold, threshold_table = choose_threshold(validation[TARGET], validation_prob)
        test_prob = model.predict_proba(test[MODEL_FEATURES])[:, 1]
        metrics, matrix = calculate_metrics(test[TARGET], test_prob, threshold)
        metrics["model"] = name
        results.append(metrics)
        threshold_payload[name] = threshold
        threshold_table.to_csv(reports / f"threshold_analysis_{name.lower().replace(' ', '_')}.csv", index=False)
        pd.DataFrame(matrix, index=["actual_legit", "actual_fraud"], columns=["pred_legit", "pred_fraud"]).to_csv(reports / f"confusion_matrix_{name.lower().replace(' ', '_')}.csv")

    recommended = max(results, key=lambda row: (row["pr_auc"], row["recall"], row["precision"]))["model"]
    save_json({
        "benchmark_scope": "Deterministic enriched demo data. Rerun on the official Kaggle CSV before quoting production performance.",
        "primary_metric": "PR-AUC",
        "models": results,
        "recommended_model": recommended,
        "cost_assumptions": {"false_negative": 25, "false_positive": 1},
    }, reports / "benchmark_metrics.json")
    save_json(threshold_payload, models / "threshold_config.json")
    LOGGER.info("Evaluation complete; recommended model: %s", recommended)


if __name__ == "__main__":
    main()
