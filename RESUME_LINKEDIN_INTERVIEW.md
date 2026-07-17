# Model Comparison

## Baseline — Logistic Regression
A class-weighted Logistic Regression pipeline provides a transparent linear benchmark. Robust scaling reduces sensitivity to extreme amount and PCA values. It is fast, stable, and suitable for explaining the effect of threshold changes.

## Advanced — XGBoost
XGBoost captures nonlinear feature interactions and applies `scale_pos_weight` to the minority class. Regularization, subsampling, and a shallow tree depth reduce overfitting risk.

## Validation Strategy
Transactions are sorted by `Time` and divided chronologically into 70% training, 15% validation, and 15% test partitions. Operating thresholds are selected on validation data using a demonstration cost ratio of 25 units per missed fraud to 1 unit per false alert.

## Recommendation
Select the model with the strongest test PR-AUC while confirming acceptable recall, precision, false-positive workload, and stability. The repository's bundled metrics come from deterministic enriched demo data and must be regenerated on the official CSV.
