# Telco Customer Churn Prediction

Predictive analytics exercise for identifying customers at risk of churn. The main deliverable is a modular Python stack plus a Jupyter Notebook that walks through EDA, feature engineering, model training, and evaluation tailored to imbalanced churn data.

## Quick start
1. Ensure Python 3.10+ and `uv` are available (`uv --version` to verify).
2. Create a virtual environment and install deps:  
   ```bash
   uv venv               # add --python 3.11 to pin an interpreter if needed
   source .venv/bin/activate  # or prefix commands with `uv run`
   uv sync               # installs deps from pyproject.toml / uv.lock
   ```
3. Download the Telco Customer Churn dataset from Kaggle and place the CSV in `data/raw/` (see below).
4. Open `notebooks/churn_model.ipynb` and run the cells; the notebook calls modular code under `src/churn`.

## Data
- Source: Kaggle “Telco Customer Churn”. Manual download for now (API setup optional).  
- Expected path: `data/raw/Telco-Customer-Churn.csv` (match exact filename used in the notebook).  
- Add any cleaned/feature-engineered outputs under `data/processed/` (ignored by git).

## Repository layout (planned)
- `notebooks/churn_model.ipynb` — main notebook for EDA, modeling, and evaluation.
- `src/churn/` — reusable Python modules (loading/cleaning, feature engineering, modeling, evaluation, viz).
- `docs/PLAN.md` — task-by-task status and decisions.
- `docs/PROJECT_CONTEXT.md` — domain context, assumptions, data notes.
- `docs/MAINTAINERS.md` — documentation rules and sync checklist.
- `data/` — local data only (ignored in git).

## Approach (target)
- Clean and explore data (fix `TotalCharges`, class balance, categorical impact such as `Contract`).
- Feature engineering: at least one derived feature (e.g., `avg_monthly_cost = TotalCharges / tenure`), encode categoricals, scale numerics.
- Model: fit at least one classifier suited for imbalanced data, evaluated with stratified CV.
- Metrics: prioritize ROC-AUC and PR-AUC; report precision/recall/F1 and a confusion matrix.
- Visualization: distributions, ROC/PR curves, confusion matrix, and feature effects.
- Deployment note: describe how to expose the trained model via REST (e.g., FastAPI POST `/predict`).

## How to run (when code is ready)
- Activate the `uv` environment, ensure data is in place, then run the notebook end-to-end.
- For script-based runs, a CLI entrypoint under `src/churn` can be added later (to batch-train/evaluate).

## Dependencies (current)
- pandas, numpy, scikit-learn, seaborn, matplotlib, jupyter (managed via `uv sync` with `uv.lock`).
