# Plan and Status

## Current status
- Repo scaffolding and documentation skeleton created.
- Base dependencies added to `pyproject.toml` / `uv.lock` (pandas, numpy, scikit-learn, seaborn, matplotlib, jupyter).
- Dataset downloaded locally to `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (kept out of git); modeling not started.
- EDA notebook scaffold added (`notebooks/churn_model.ipynb`) to load data and explore types/target/categorical churn.
- Notebook now includes baseline preprocessing (scaling + one-hot), derived feature, and logistic regression with stratified CV + hold-out eval.
- Added multi-model comparison (LogReg, KNN, SVM, RandomForest) with stratified CV and hold-out metrics table/visualization in notebook.
- Added CV metrics visualization and interpretation notes to notebook (focus on PR-AUC/recall for imbalance).
- Added modular helpers in `src/churn` (`data.py`, `features.py`, `model.py`) for loading/cleaning, feature prep, and model CV.
- Added evaluation (`src/churn/eval.py`) and visualization (`src/churn/viz.py`) helpers.

## Tasks
- [x] Create docs structure (`README.md`, `docs/PROJECT_CONTEXT.md`, `docs/PLAN.md`, `docs/MAINTAINERS.md`).
- [x] Set up Python project with `uv` (`pyproject.toml`, `uv.lock`, lint/format config if needed); base deps added.
- [x] Download dataset to `data/raw/` and document exact filename/path (checksum recorded in PROJECT_CONTEXT).
- [x] Perform initial EDA in notebook (load data, fix `TotalCharges` type issues, target distribution, Contract vs Churn).
- [ ] Build modular code under `src/churn` (loading/cleaning, features, modeling, evaluation, viz)
  - [x] `data.py`: load_raw(path) z validacijo obstoja; clean(df) za `TotalCharges` (numeric coercion + NaN handling), tipi numerike; stratified train/test split helper.
  - [x] `features.py`: add_features(df) (npr. `avg_monthly_cost`); build_preprocessor (cat one-hot + num scaler) in vrni feature_names.
  - [x] `model.py`: make models (LogReg/KNN/SVM/RF) in pipelines + stratified CV helper.
  - [x] `eval.py`: evaluate(train/test, threshold opcija) vrne metrike + confusion matrix; tune_threshold helper; classification report.
  - [x] `viz.py`: plot_class_balance; plot_roc_pr; plot_confusion_matrix; plot_feature_importance (coef/importances).
  - [x] Notebook skeleton (`notebooks/churn_model_EDA.ipynb`): EDA, čiščenje + feature eng, CV rezultati, končna eval + viz, modulized pipelines appended.
  - [x] Docs update: README (uporaba modulov/notebooka, rezultati, REST), PLAN, PROJECT_CONTEXT (ugotovitve o podatkih).
  - [x] Added API smoke tests (`tests/test_app.py`) for `/health` and `/predict`.
- [x] Develop `notebooks/churn_model.ipynb` that uses the modular code.
- [x] Run stratified CV, collect metrics (ROC-AUC, PR-AUC, precision/recall/F1), and generate plots.
- [x] Summarize results and usage in `README.md`; update PLAN/CONTEXT with decisions and findings.
- [x] Describe REST exposure approach in README.
- [ ] REST tech plan and tasks
  - [x] Serialize trained pipeline (preprocessor + model) to `models/churn_pipeline.joblib`.
  - [x] Add FastAPI skeleton with Pydantic schema for features, `/predict` (proba + label with threshold), `/health`.
  - [ ] Optionally add Dockerfile to serve app on port 8000.
  - [x] Document run steps (uv install, joblib path, env vars) in README.

## Decisions and assumptions
- Kaggle dataset will be obtained manually and kept out of git.
- Use stratified CV to handle class imbalance; prefer metrics resilient to imbalance (ROC-AUC, PR-AUC).
- Code will be callable from notebook to keep logic tested and modular.

## Next steps
- Inspect schema quirks in the downloaded data (`TotalCharges`, missing values).
- Build module skeletons and notebook to exercise the pipeline with the newly added dependencies.
