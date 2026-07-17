"""Create model-ready transaction features without target leakage."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from utils import configure_logging

LOGGER = logging.getLogger(__name__)
TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
MODEL_FEATURES = PCA_FEATURES + ["Amount", "log_amount", "hour", "hour_sin", "hour_cos", "day"]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive cyclical time and amount features from the cleaned data."""
    required = {"Time", "Amount", TARGET, *PCA_FEATURES}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Cannot engineer features; missing {sorted(missing)}")
    output = frame.copy()
    output["log_amount"] = np.log1p(output["Amount"])
    output["hour"] = (output["Time"] / 3600.0) % 24.0
    output["day"] = np.floor(output["Time"] / 86400.0)
    output["hour_sin"] = np.sin(2 * np.pi * output["hour"] / 24.0)
    output["hour_cos"] = np.cos(2 * np.pi * output["hour"] / 24.0)
    return output[MODEL_FEATURES + [TARGET, "Time"]]


def temporal_split(frame: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15):
    """Split chronologically to mimic deployment and reduce temporal leakage."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test partition")
    ordered = frame.sort_values("Time").reset_index(drop=True)
    train_end = int(len(ordered) * train_fraction)
    validation_end = int(len(ordered) * (train_fraction + validation_fraction))
    return ordered.iloc[:train_end].copy(), ordered.iloc[train_end:validation_end].copy(), ordered.iloc[validation_end:].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/clean_transactions.csv")
    parser.add_argument("--output", default="data/processed/model_features.csv")
    args = parser.parse_args()
    configure_logging()
    clean = pd.read_csv(args.input)
    featured = engineer_features(clean)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output, index=False)
    LOGGER.info("Saved model-ready features to %s", output)


if __name__ == "__main__":
    main()
