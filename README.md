# Exploratory Data Analysis Report

## Official Dataset Profile
- Rows: **284,807**
- Columns: **31**
- Predictors: `Time`, `Amount`, and anonymized `V1`–`V28`
- Target: `Class`
- Fraud cases: **492**
- Legitimate cases: **284,315**
- Fraud prevalence: approximately **0.173%**
- Missing values: **0** in the published dataset profile
- Exact duplicate rows: **1,081** commonly identified during direct CSV inspection

## Data Types
All columns are numeric. `Class` is binary, `Time` and `Amount` are continuous, and V1–V28 are PCA-transformed continuous variables.

## Quality Findings
1. Severe class imbalance makes accuracy misleading.
2. Exact duplicates should be removed before splitting to prevent leakage.
3. Amount is strongly right-skewed and benefits from a log transformation.
4. Time is elapsed seconds rather than a timestamp; derived cyclical features are approximate.
5. PCA anonymization protects confidentiality but limits semantic interpretation.
6. The dataset covers roughly two days, which limits long-term drift analysis.

## Outlier Analysis
Extreme values in PCA components and transaction amount may represent legitimate edge cases or fraud signal. They are not automatically removed. Robust scaling is used for the baseline, while tree models retain raw ordering information.

## Target Analysis
The minority class is rare enough that a trivial all-legitimate classifier would exceed 99.8% accuracy while detecting no fraud. PR-AUC, precision, recall, F1, alert volume, and false negatives are therefore more decision-relevant.

## Visuals
See `visuals/` for class prevalence, amount and time distributions, correlation structure, PR/ROC curves, confusion matrices, feature importance, threshold trade-offs, and model comparison.
