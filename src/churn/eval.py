"""
Evaluation utilities for churn models.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """
    Fit a model, generate predictions (optionally with a custom threshold),
    and return key metrics for the positive class.
    """
    model.fit(X_train, y_train)
    y_scores = _predict_scores(model, X_test)
    y_pred = _predict_labels(y_scores, model, X_test, threshold)

    roc = roc_auc_score(y_test, y_scores)
    pr = average_precision_score(y_test, y_scores)
    rep = classification_report(y_test, y_pred, output_dict=True)
    pos = rep["1"]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "precision": pos["precision"],
        "recall": pos["recall"],
        "f1": pos["f1-score"],
        "support": pos["support"],
        "confusion_matrix": cm,
        "classification_report": rep,
    }


def tune_threshold(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    metric: str = "f1",
) -> Tuple[float, float]:
    """
    Choose a threshold that maximizes the requested metric ('f1' or 'precision'/'recall').
    Returns (best_threshold, best_metric_value).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)

    if metric == "f1":
        idx = np.nanargmax(f1_scores)
        return float(thresholds[idx]), float(f1_scores[idx])
    if metric == "precision":
        idx = np.nanargmax(precisions[:-1])
        return float(thresholds[idx]), float(precisions[idx])
    if metric == "recall":
        idx = np.nanargmax(recalls[:-1])
        return float(thresholds[idx]), float(recalls[idx])
    raise ValueError(f"Unsupported metric: {metric}")


def _predict_scores(model, X_test):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    raise AttributeError("Model lacks predict_proba and decision_function.")


def _predict_labels(y_scores, model, X_test, threshold: Optional[float]):
    if threshold is None:
        # fall back to model default
        return model.predict(X_test)
    return (y_scores >= threshold).astype(int)
