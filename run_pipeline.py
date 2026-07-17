# Model Evaluation

## Why Accuracy Is Secondary
At approximately 0.173% fraud prevalence, accuracy is dominated by legitimate transactions. A model can appear highly accurate while failing to identify fraud.

## Metrics
- **PR-AUC:** primary ranking metric for a rare positive class
- **Recall:** percentage of fraud cases captured
- **Precision:** percentage of alerts that are truly fraudulent
- **F1:** harmonic balance of precision and recall
- **ROC-AUC:** secondary discrimination metric
- **Balanced accuracy:** equal emphasis on both classes
- **Matthews correlation coefficient:** balanced binary classification summary
- **Confusion matrix:** operational counts of true/false approvals and alerts
- **False-positive rate:** customer-friction and analyst-workload indicator

## Threshold Policy
A classification threshold is selected on validation data using explicit error costs. The example configuration assigns a 25× cost to a missed fraud relative to a false alert. A real organization must replace this assumption with transaction amount, chargeback loss, review expense, customer lifetime value, and authentication-friction estimates.

## Leakage Controls
- Duplicate removal precedes splitting.
- Validation and test data are not resampled.
- Threshold selection uses validation only.
- The latest chronological partition is reserved for final reporting.

## Result Interpretation
Use `reports/benchmark_metrics.json` for the exact bundled demonstration results. Do not quote those metrics as official full-dataset performance until the Kaggle data has been downloaded and the pipeline rerun.
