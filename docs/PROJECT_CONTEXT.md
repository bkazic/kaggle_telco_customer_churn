# Project Context

## Problem
- Telecom provider wants to predict customer churn for proactive retention.
- Target variable: `Churn` (Yes/No) from the Kaggle “Telco Customer Churn” dataset.
- Horizon: next-month churn risk.

## Data notes
- Source: Kaggle CSV (manual download). Expected at `data/raw/Telco-Customer-Churn.csv`.
- Known quirks: `TotalCharges` is numeric but may be read as string; blanks need coercion or imputation.
- Class balance: churn is typically minority; plan to check ratio and handle via stratified CV and suitable metrics.
- Key categorical signals to inspect: `Contract`, `PaymentMethod`, `InternetService`, `Partner/Dependents`, `TechSupport`.

## Modeling intent
- Modular pipeline: load/clean → feature engineering (encoding/scaling) → modeling → evaluation/viz.
- Feature ideas: `avg_monthly_cost = TotalCharges / tenure`, tenure buckets, payment/contract risk flags.
- Evaluation focus: ROC-AUC, PR-AUC, precision/recall/F1; confusion matrix for operational clarity.
- Cross-validation: stratified folds to guard against overfitting and reflect imbalance.

## Constraints and assumptions
- Work locally; dataset stored outside git (ignored).
- Tooling: Python + `uv` for dependency management; Jupyter Notebook as primary narrative artifact.
- Deployment description (not implemented): FastAPI/REST endpoint exposing a persisted model + preprocessing stack.

## Open questions (for later resolution)
- Acceptable model families (e.g., allow tree-based ensembles vs. baseline logistic regression only).
- SLA for inference latency and throughput if/when served via API.
- Whether to include cost-sensitive thresholds aligned with business KPIs.
