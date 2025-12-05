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
- Current local copy: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (sha256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`). Keep dataset out of git; store backups internally if Kaggle link changes.
- Class ratio observed: ~26.5% churn.

## Modeling intent
- Modular pipeline: load/clean → feature engineering (encoding/scaling) → modeling → evaluation/viz.
- Feature ideas: `avg_monthly_cost = TotalCharges / tenure`, tenure buckets, payment/contract risk flags.
- Evaluation focus: ROC-AUC, PR-AUC, precision/recall/F1; confusion matrix for operational clarity.
- Cross-validation: stratified folds to guard against overfitting and reflect imbalance.
- Initial results (numeric baseline): Logistic Regression performs best (ROC-AUC ~0.81, PR-AUC ~0.60, recall ~0.74); SVM close; KNN/RF lower recall.

## Constraints and assumptions
- Work locally; dataset stored outside git (ignored).
- Tooling: Python + `uv` for dependency management; Jupyter Notebook as primary narrative artifact.
- Deployment description (not implemented): FastAPI/REST endpoint exposing a persisted model + preprocessing stack.

## Open questions (for later resolution)
- Acceptable model families (e.g., allow tree-based ensembles vs. baseline logistic regression only).
- SLA for inference latency and throughput if/when served via API.
- Whether to include cost-sensitive thresholds aligned with business KPIs.
