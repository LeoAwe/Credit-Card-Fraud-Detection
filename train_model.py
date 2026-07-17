"""Generate a deterministic, enriched fraud-demo dataset.

This generator mirrors the official schema but does not reproduce real records.
The demo intentionally enriches fraud prevalence so tests and the Streamlit app
can be exercised reliably. It must not be presented as the Kaggle dataset.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from utils import configure_logging

LOGGER = logging.getLogger(__name__)
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]


def generate_demo(n_rows: int = 30000, fraud_rate: float = 0.01, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic transaction table with the official 31-column schema."""
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")
    rng = np.random.default_rng(seed)
    n_fraud = max(2, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    legitimate = rng.normal(0, 1.05, size=(n_legit, 28))
    fraud = rng.normal(0, 1.20, size=(n_fraud, 28))

    # Create two overlapping nonlinear fraud subtypes instead of one linearly
    # separable cluster. This makes the demo useful for comparing a linear
    # baseline with a tree-based model while remaining fully synthetic.
    split = n_fraud // 2
    fraud[:split, 3] += 1.25
    fraud[:split, 9] -= 1.10
    fraud[:split, 13] -= 1.25
    fraud[:split, 16] -= 0.90
    fraud[split:, 3] -= 1.10
    fraud[split:, 10] += 1.20
    fraud[split:, 11] -= 1.00
    fraud[split:, 16] += 0.95

    # Inject legitimate edge cases that partially resemble both fraud groups.
    edge_count = max(1, int(n_legit * 0.025))
    edge_idx = rng.choice(n_legit, size=edge_count, replace=False)
    half = edge_count // 2
    legitimate[edge_idx[:half], 3] += 0.9
    legitimate[edge_idx[:half], 13] -= 0.8
    legitimate[edge_idx[half:], 3] -= 0.8
    legitimate[edge_idx[half:], 10] += 0.8

    legit_amount = rng.lognormal(mean=3.3, sigma=1.05, size=n_legit)
    fraud_amount = rng.lognormal(mean=3.65, sigma=1.10, size=n_fraud)
    legit_time = rng.uniform(0, 172800, size=n_legit)
    fraud_time = rng.uniform(0, 172800, size=n_fraud)

    legit_df = pd.DataFrame(legitimate, columns=PCA_COLUMNS)
    fraud_df = pd.DataFrame(fraud, columns=PCA_COLUMNS)
    legit_df.insert(0, "Time", legit_time)
    fraud_df.insert(0, "Time", fraud_time)
    legit_df["Amount"] = legit_amount
    fraud_df["Amount"] = fraud_amount
    legit_df["Class"] = 0
    fraud_df["Class"] = 1

    frame = pd.concat([legit_df, fraud_df], ignore_index=True)
    frame = frame.sample(frac=1, random_state=seed).sort_values("Time").reset_index(drop=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=30000)
    parser.add_argument("--fraud-rate", type=float, default=0.01)
    parser.add_argument("--output", default="data/sample_data/fraud_demo.csv")
    args = parser.parse_args()
    configure_logging()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_demo(args.rows, args.fraud_rate)
    frame.to_csv(output, index=False)
    LOGGER.info("Saved %s demo rows to %s", len(frame), output)


if __name__ == "__main__":
    main()
