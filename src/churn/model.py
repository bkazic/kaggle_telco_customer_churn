"""
Model utilities for churn classification.
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

SCORING_DEFAULT = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


def build_models() -> Dict[str, Pipeline]:
    """
    Build a dictionary of baseline models with scaling handled upstream in a preprocessor.
    (Preprocessor should be injected in make_pipeline.)
    """
    models: Dict[str, Pipeline] = {
        "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        ),
    }
    return models


def make_pipelines(preprocessor: ColumnTransformer, models: Dict[str, object]) -> Dict[str, Pipeline]:
    """
    Wrap estimators with a shared preprocessor.
    """
    return {name: Pipeline([("prep", preprocessor), ("clf", est)]) for name, est in models.items()}


def run_cv(
    pipelines: Dict[str, Pipeline],
    X,
    y,
    scoring: Dict[str, str] = SCORING_DEFAULT,
    n_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
):
    """
    Run stratified cross-validation for all pipelines.
    Returns a list of dicts with mean/std per metric.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []
    for name, pipe in pipelines.items():
        res = cross_validate(pipe, X, y, cv=skf, scoring=scoring, n_jobs=n_jobs)
        rows.append(
            {
                "model": name,
                **{m: res[f"test_{m}"].mean() for m in scoring},
                **{f"{m}_std": res[f"test_{m}"].std() for m in scoring},
            }
        )
    return rows
