"""Load trained artifacts and score individual transactions."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd
from xgboost import XGBClassifier

from feature_engineering import MODEL_FEATURES, engineer_features
from utils import load_json


def load_model(model_name: str = "advanced", models_dir: str | Path = "models"):
    """Load the requested model artifact and its operating threshold."""
    directory = Path(models_dir)
    thresholds = load_json(directory / "threshold_config.json")
    if model_name == "baseline":
        return joblib.load(directory / "baseline_logistic_regression.joblib"), float(thresholds["Logistic Regression"]), "Logistic Regression"
    model = XGBClassifier(); model.load_model(directory / "advanced_xgboost.json")
    return model, float(thresholds["XGBoost"]), "XGBoost"


def score_transaction(raw_record: Mapping[str, float], model_name: str = "advanced", models_dir: str | Path = "models") -> dict:
    """Score one raw transaction using the official schema."""
    frame = pd.DataFrame([raw_record])
    frame["Class"] = 0
    featured = engineer_features(frame)
    model, threshold, algorithm = load_model(model_name, models_dir)
    probability = float(model.predict_proba(featured[MODEL_FEATURES])[:, 1][0])
    return {
        "algorithm": algorithm,
        "fraud_probability": probability,
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "decision": "Review / decline" if probability >= threshold else "Approve / monitor",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amount", type=float, default=100.0)
    parser.add_argument("--time", type=float, default=60000.0)
    parser.add_argument("--model", choices=["baseline", "advanced"], default="advanced")
    args = parser.parse_args()
    record = {"Time": args.time, "Amount": args.amount, **{f"V{i}": 0.0 for i in range(1, 29)}}
    print(score_transaction(record, args.model))


if __name__ == "__main__":
    main()
