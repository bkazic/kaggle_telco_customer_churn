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

## Modular code (under `src/churn`)
- `data.py`: load dataset, coerce `TotalCharges`, drop tenure=0, stratified split helper.
- `features.py`: add derived features (e.g., `avg_monthly_cost`), split numeric/categorical, build preprocessors (scaling + one-hot).
- `model.py`: build baseline estimators (LogReg/KNN/SVM/RF), wrap in pipelines, run stratified CV.
- `eval.py`: fit/evaluate models with ROC/PR-AUC, precision/recall/F1, confusion matrix; threshold tuning helper.
- `viz.py`: quick plots for class balance, ROC/PR curves, and confusion matrices.

## Results snapshot (CV, numeric-only baseline)
- Class balance: ~26.5% churn.
- 5-fold stratified CV (positive class = churn), mean scores:

  | Model | ROC-AUC | PR-AUC | Recall | F1 |
  | --- | --- | --- | --- | --- |
  | LogReg | ~0.81 | ~0.60 | ~0.74 | ~0.59 |
  | SVM | ~0.80 | ~0.54 | ~0.74 | ~0.59 |
  | KNN | ~0.80 | ~0.59 | ~0.46 | ~0.53 |
  | RandomForest | ~0.77 | ~0.56 | ~0.45 | ~0.50 |

- Interpretation: prioritize PR-AUC/recall for churn; default to LogReg for balance + interpretability (SVM close; KNN/RF lower recall).

## Interpretation notes (CV results)
- **Metrics in brief**:
  - ROC-AUC = overall ranking quality.
  - PR-AUC = how well we surface churners when positives are rare.
  - Recall = % churners caught; precision = % of our flags that are truly churn; F1 balances precision/recall.
- **Objective trade-off**:
  - If we care about saving as many churners as possible, favor higher recall/PR-AUC (accept more outreach).
  - If outreach is costly, favor higher precision (fewer false alarms).
- **Results (5-fold CV averages)**:
  - **LogReg** (~0.81 ROC-AUC, ~0.60 PR-AUC, recall ~0.74, F1 ~0.59): best balance—high recall, decent precision, stable, easy to explain.
  - **SVM** (~0.80 ROC-AUC, ~0.54 PR-AUC, recall ~0.74): similar recall but lower PR-AUC → more false positives; viable, less interpretable.
  - **KNN** (~0.80 ROC-AUC, ~0.59 PR-AUC, recall ~0.46): higher precision but misses many churners; weaker if goal is to catch leavers.
  - **RandomForest** (~0.77 ROC-AUC, ~0.56 PR-AUC, recall ~0.45): weakest recall/ROC here; unlikely top pick.
- **Recommendation**:
  - Default to **Logistic Regression** (best PR-AUC/recall balance + interpretability).
  - Consider **SVM** only if a slight gain elsewhere justifies complexity.
  - Skip **KNN/RF** as primaries due to low recall.

## REST exposure (concept)
- Persist the trained pipeline (preprocessor + model) with `joblib` to `models/churn_pipeline.joblib` (`uv run python scripts/train_pipeline.py`).
- Serve via FastAPI (`uv run uvicorn app:app --reload --port 8000`):
  - Pydantic schema matches training features; `POST /predict` accepts a list of records, returns probability + label (threshold param).
  - `GET /health` reports model-loaded status.
- (Optional) Add a `Dockerfile` to containerize the API if you need deployment packaging.

## How to test the API
1. Train/save the pipeline: `uv run python scripts/train_pipeline.py` (writes `models/churn_pipeline.joblib`).
2. Start API: `uv run uvicorn app:app --reload --port 8000`.
3. Health check: `curl -s http://localhost:8000/health`.
4. Prediction (example payload):
   ```bash
   curl -s -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '[{
       "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
       "tenure":12,"PhoneService":"Yes","MultipleLines":"No",
       "InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes",
       "DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes",
      "StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes",
      "PaymentMethod":"Electronic check","MonthlyCharges":65.0,"TotalCharges":780.0
    }]'
   ```
   Expect probability 0–1 and a label (0/1). Adjust `?threshold=0.6` to tune precision/recall trade-off.
5. Default threshold can be set via env var `THRESHOLD` (e.g., `THRESHOLD=0.6 uv run uvicorn app:app --reload --port 8000`). Response echoes the threshold used.

## Tests
- Ensure the model file exists (`uv run python scripts/train_pipeline.py`).
- Run API smoke tests: `uv run pytest -q tests/test_app.py`

## Dependencies (current)
- pandas, numpy, scikit-learn, seaborn, matplotlib, jupyter (managed via `uv sync` with `uv.lock`).
