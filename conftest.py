"""Validate and clean credit-card transaction records."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from utils import configure_logging, save_json

LOGGER = logging.getLogger(__name__)
EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def validate_schema(frame: pd.DataFrame) -> None:
    """Raise a clear error when the official dataset schema is not present."""
    missing = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(EXPECTED_COLUMNS))
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if extra:
        LOGGER.warning("Unexpected columns will be dropped: %s", extra)


def preprocess_dataframe(frame: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean a raw transaction dataframe and return a quality report."""
    validate_schema(frame)
    working = frame[EXPECTED_COLUMNS].copy()
    original_rows = len(working)
    missing_before = int(working.isna().sum().sum())
    duplicate_count = int(working.duplicated().sum())

    for column in EXPECTED_COLUMNS:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    working = working.dropna(subset=EXPECTED_COLUMNS)
    working = working[working["Class"].isin([0, 1])]
    working = working[(working["Time"] >= 0) & (working["Amount"] >= 0)]
    if drop_duplicates:
        working = working.drop_duplicates()

    working["Class"] = working["Class"].astype("int8")
    working = working.sort_values("Time").reset_index(drop=True)
    report = {
        "input_rows": original_rows,
        "output_rows": len(working),
        "rows_removed": original_rows - len(working),
        "missing_cells_before": missing_before,
        "exact_duplicates_before": duplicate_count,
        "fraud_rows_after": int(working["Class"].sum()),
        "fraud_rate_after": float(working["Class"].mean()),
        "columns": len(working.columns),
    }
    return working, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/creditcard.csv")
    parser.add_argument("--output", default="data/processed/clean_transactions.csv")
    parser.add_argument("--report", default="reports/data_quality.json")
    args = parser.parse_args()
    configure_logging()
    try:
        raw = pd.read_csv(args.input)
        clean, report = preprocess_dataframe(raw)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(output, index=False)
        save_json(report, args.report)
        LOGGER.info("Saved %s cleaned rows to %s", len(clean), output)
    except Exception:
        LOGGER.exception("Preprocessing failed")
        raise


if __name__ == "__main__":
    main()
