# Business Recommendations

## Executive Summary
Fraud detection is a decision system, not merely a classifier. The model should rank risk, while policy combines model probability with transaction amount, customer history, authentication options, and investigation capacity.

## Key Findings
1. Fraud prevalence is extremely low, making PR-AUC and alert quality more important than accuracy.
2. A flexible threshold allows the same model to support review, step-up authentication, or decline workflows.
3. False positives create direct customer friction and indirect operational cost.
4. Fraud patterns and customer behavior can drift rapidly.
5. Anonymized public data supports technique demonstration, not production validation.

## Recommendations
- Use three decision bands: approve, step-up/review, and high-risk hold.
- Tune thresholds by channel, amount, and investigation capacity.
- Track fraud captured per 1,000 alerts and false positives per 10,000 legitimate transactions.
- Retrain on confirmed outcomes using delayed-label controls.
- Add rule and velocity features, device intelligence, merchant risk, and customer history in a real implementation.
- Run champion–challenger experiments before policy changes.

## Risk Assessment
- **Customer harm:** false declines can block legitimate spending.
- **Financial risk:** false negatives generate chargeback and fraud losses.
- **Model risk:** drift, calibration failure, and leakage can inflate offline results.
- **Compliance risk:** automated adverse actions require governance, documentation, and appeal/override paths.
- **Security risk:** model endpoints and feature pipelines must not expose sensitive data.

## Future Opportunities
- Probability calibration
- Time-window and account-level velocity features
- Graph and device-network signals
- Semi-supervised anomaly detection for emerging fraud
- Real-time feature serving and monitoring
- Cost-sensitive optimization using transaction-specific exposure
