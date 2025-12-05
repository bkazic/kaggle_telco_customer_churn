"""
Visualization helpers for churn analysis.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix


def plot_class_balance(y):
    ax = sns.countplot(x=y)
    ax.set_title("Class balance")
    return ax


def plot_roc_pr(y_true, y_scores):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_true, y_scores, ax=axes[0])
    axes[0].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_true, y_scores, ax=axes[1])
    axes[1].set_title("PR curve")
    fig.tight_layout()
    return axes


def plot_confusion_matrix(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    return ax
