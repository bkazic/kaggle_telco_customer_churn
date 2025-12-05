"""
Feature engineering and preprocessing utilities.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features. Currently:
    - avg_monthly_cost: TotalCharges / tenure (fallback to MonthlyCharges when tenure<=0 or NaN)
    """
    out = df.copy()
    denom = out["tenure"].replace({0: np.nan})
    avg_cost = out["TotalCharges"].astype(float).div(denom)
    avg_cost = avg_cost.fillna(out["MonthlyCharges"])
    out["avg_monthly_cost"] = avg_cost
    return out


def split_features(
    df: pd.DataFrame,
    target: str = "Churn",
    drop_cols: Optional[Iterable[str]] = None,
    numeric_override: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """
    Split dataframe into X, y and lists of numeric/categorical columns.
    drop_cols: columns to exclude (e.g., IDs)
    numeric_override: explicitly set numeric columns (else inferred by dtype)
    """
    drop_cols = set(drop_cols or [])
    cols = [c for c in df.columns if c not in drop_cols and c != target]
    y = df[target].map({"No": 0, "Yes": 1}) if target in df.columns else None
    X = df[cols].copy()

    if numeric_override is not None:
        num_cols = list(numeric_override)
    else:
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return X, y, num_cols, cat_cols


def build_preprocessor(
    num_cols: Iterable[str],
    cat_cols: Iterable[str],
    sparse_output: bool = False,
) -> ColumnTransformer:
    """
    Create a ColumnTransformer with scaling for numeric and one-hot for categorical features.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(num_cols)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output), list(cat_cols)),
        ]
    )


def transform_features(
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
    num_cols: Iterable[str],
    cat_cols: Iterable[str],
):
    """
    Fit the preprocessor on df and return transformed array plus feature names.
    """
    preprocessor.fit(df)
    transformed = preprocessor.transform(df)
    cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(cat_cols)
    feature_names = list(num_cols) + list(cat_names)
    return transformed, feature_names
