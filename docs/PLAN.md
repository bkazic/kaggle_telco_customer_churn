# Plan and Status

## Current status
- Repo scaffolding and documentation skeleton created.
- Base dependencies added to `pyproject.toml` / `uv.lock` (pandas, numpy, scikit-learn, seaborn, matplotlib, jupyter).
- Data not yet downloaded; modeling not started.

## Tasks
- [x] Create docs structure (`README.md`, `docs/PROJECT_CONTEXT.md`, `docs/PLAN.md`, `docs/MAINTAINERS.md`).
- [x] Set up Python project with `uv` (`pyproject.toml`, `uv.lock`, lint/format config if needed); base deps added.
- [ ] Download dataset to `data/raw/` and document exact filename/path.
- [ ] Build modular code under `src/churn` (loading/cleaning, features, modeling, evaluation, viz).
- [ ] Develop `notebooks/churn_model.ipynb` that uses the modular code.
- [ ] Run stratified CV, collect metrics (ROC-AUC, PR-AUC, precision/recall/F1), and generate plots.
- [ ] Summarize results and usage in `README.md`; update PLAN/CONTEXT with decisions and findings.
- [ ] Describe REST exposure approach in README.

## Decisions and assumptions
- Kaggle dataset will be obtained manually and kept out of git.
- Use stratified CV to handle class imbalance; prefer metrics resilient to imbalance (ROC-AUC, PR-AUC).
- Code will be callable from notebook to keep logic tested and modular.

## Next steps
- Download data and confirm schema quirks (`TotalCharges`, missing values).
- Build module skeletons and notebook to exercise the pipeline with the newly added dependencies.
