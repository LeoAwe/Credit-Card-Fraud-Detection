# Data Dictionary

| Field | Type | Description |
|---|---|---|
| Time | numeric | Seconds elapsed between each transaction and the first transaction in the dataset. |
| V1–V28 | numeric | Anonymized principal components produced from confidential source features. |
| Amount | numeric | Transaction amount. |
| Class | binary integer | Target: 1 indicates fraud; 0 indicates a legitimate transaction. |
| log_amount | engineered numeric | `log1p(Amount)` to reduce right skew. |
| hour | engineered numeric | Approximate hour within a 24-hour cycle. |
| hour_sin / hour_cos | engineered numeric | Cyclical representation of hour. |
| day | engineered numeric | Approximate day index derived from elapsed seconds. |

The public source contains 31 columns: 30 predictors and the target. V1–V28 are intentionally anonymized, so feature-level business explanations should be treated cautiously.
