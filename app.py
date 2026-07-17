# Credit Card Fraud Detection

[![CI](https://github.com/Rachel-Oyeyemi/Credit-Card-Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Rachel-Oyeyemi/Credit-Card-Fraud-Detection/actions)

A recruiter-ready machine-learning portfolio project demonstrating rare-event classification, chronological validation, cost-sensitive thresholding, model governance, visualization, automated testing, Streamlit deployment, and executive communication.

> **Important:** The repository bundles deterministic enriched synthetic data and demo model artifacts so the application runs immediately. Download the official Kaggle CSV and rerun the pipeline before quoting final performance or considering real-world use.

## Project Overview
The project identifies high-risk card transactions using a transparent class-weighted Logistic Regression baseline and an advanced XGBoost classifier. It emphasizes the business trade-off between missed fraud and false alerts rather than optimizing raw accuracy.

## Business Problem
Payment teams need to reduce fraud losses without unnecessarily declining legitimate transactions or overwhelming investigators. A successful solution must rank risk, choose an operating threshold, and support review or step-up authentication workflows.

## Dataset Source
- Kaggle: `mlg-ulb/creditcardfraud`
- 284,807 transactions
- 31 columns
- 492 fraud cases (approximately 0.173%)
- 30 predictors: `Time`, `Amount`, and anonymized `V1`–`V28`
- Target: `Class`
- Published profile: no missing values
- Direct CSV inspection commonly identifies 1,081 exact duplicates

## Methodology
1. Download and validate the official CSV.
2. Remove invalid records and exact duplicates.
3. Engineer log-amount and cyclical time features.
4. Split chronologically into 70% train, 15% validation, and 15% test.
5. Train class-weighted Logistic Regression and XGBoost.
6. Select thresholds on validation data using weighted error cost.
7. Evaluate once on the untouched latest test period.
8. Package models, reports, visuals, tests, app, and executive materials.

## Feature Engineering
- `log_amount`
- Approximate `hour` and `day`
- Cyclical `hour_sin` and `hour_cos`
- Original anonymized principal components V1–V28

## Model Evaluation
Accuracy is reported but treated as secondary. The primary metric is PR-AUC, supported by precision, recall, F1, ROC-AUC, balanced accuracy, Matthews correlation, confusion matrices, and false-positive workload.

### Bundled Demo Benchmark
| Model | PR-AUC | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.052 | 0.086 | 0.167 | 0.113 | 0.779 |
| XGBoost | 0.236 | 0.264 | 0.292 | 0.277 | 0.864 |

**Recommended demo model:** XGBoost

These numbers come from deterministic enriched demo data with 1% fraud prevalence. They are not official full-dataset results.

## Business Impact
- Prioritize analyst review queues
- Trigger step-up authentication for medium-risk transactions
- Reduce preventable fraud loss
- Quantify customer-friction and false-positive trade-offs
- Support champion–challenger model governance

## Repository Structure
```text
├── app/                       # Multi-page Streamlit app
├── data/raw/                  # Official Kaggle CSV location
├── data/processed/            # Generated clean and model-ready files
├── data/sample_data/          # Bundled deterministic preview
├── docs/                      # Architecture and model card
├── models/                    # Saved baseline, XGBoost, and thresholds
├── notebooks/                 # Four end-to-end notebooks
├── presentation/              # 10-slide executive deck and generator
├── reports/                   # Metrics, thresholds, confusion matrices
├── src/                       # Production-style pipeline modules
├── tests/                     # Unit and smoke tests
├── visuals/                   # EDA and evaluation charts
├── PROJECT_CHARTER.md
├── EDA_REPORT.md
├── MODEL_COMPARISON.md
├── MODEL_EVALUATION.md
├── BUSINESS_RECOMMENDATIONS.md
├── RESUME_LINKEDIN_INTERVIEW.md
├── run_pipeline.py
└── requirements.txt
```

## How to Run
```bash
git clone https://github.com/Rachel-Oyeyemi/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Option A: immediately run the bundled demo pipeline
python run_pipeline.py

# Option B: authenticate to Kaggle, download, and run the official dataset
python src/download_data.py --source auto
python run_pipeline.py --input data/raw/creditcard.csv

streamlit run app/app.py
pytest -q
```

## Kaggle Authentication
Use KaggleHub authentication or place the Kaggle API credential where the Kaggle CLI expects it. Never commit `kaggle.json` or API tokens.

## Responsible Use
This is an educational portfolio project, not a real payment-decision system. A production implementation requires institution-specific data, calibration, real cost estimates, security controls, delayed-label handling, fairness review, model-risk governance, and human override processes.

## Future Improvements
- Probability calibration
- Transaction-specific cost optimization
- Account, device, merchant, and velocity features
- Graph-based fraud rings
- Real-time feature serving
- Drift and delayed-label monitoring
- Champion–challenger deployment
