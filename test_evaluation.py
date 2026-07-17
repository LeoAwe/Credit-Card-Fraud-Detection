"""Train baseline Logistic Regression and advanced XGBoost fraud models."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from feature_engineering import MODEL_FEATURES, TARGET, temporal_split
from utils import configure_logging, save_json

LOGGER = logging.getLogger(__name__)


def build_baseline() -> Pipeline:
    """Return a transparent, class-weighted Logistic Regression pipeline."""
    return Pipeline([
        ("scaler", RobustScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        )),
    ])


def build_advanced(scale_pos_weight: float) -> XGBClassifier:
    """Return a regularized XGBoost classifier for severe class imbalance."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=5.0,
        gamma=0.1,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )


def train_models(frame: pd.DataFrame):
    """Train both models and return models plus temporal partitions."""
    train, validation, test = temporal_split(frame)
    X_train, y_train = train[MODEL_FEATURES], train[TARGET]
    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    if positive == 0:
        raise ValueError("Training data contains no fraud cases")
    scale_pos_weight = negative / positive

    baseline = build_baseline().fit(X_train, y_train)
    advanced = build_advanced(scale_pos_weight).fit(X_train, y_train)
    return baseline, advanced, train, validation, test, scale_pos_weight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/model_features.csv")
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()
    configure_logging()
    frame = pd.read_csv(args.input)
    baseline, advanced, train, validation, test, weight = train_models(frame)
    directory = Path(args.models_dir)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, directory / "baseline_logistic_regression.joblib")
    advanced.save_model(directory / "advanced_xgboost.json")
    joblib.dump({"validation": validation, "test": test}, directory / "evaluation_partitions.joblib")
    save_json({
        "features": MODEL_FEATURES,
        "target": TARGET,
        "split_strategy": "chronological 70/15/15",
        "scale_pos_weight": weight,
        "random_seed": 42,
        "training_rows": len(train),
    }, directory / "model_metadata.json")
    LOGGER.info("Saved models to %s", directory)


if __name__ == "__main__":
    main()
