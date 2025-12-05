"""
Data loading and basic cleaning utilities for the churn dataset.
"""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def resolve_data_path(data_path: Optional[str | Path] = None) -> Path:
    """
    Resolve a usable dataset path. If none provided, fall back to the default under data/raw.
    """
    if data_path is None:
        cand = DEFAULT_DATA_PATH
        if not cand.exists():
            raise FileNotFoundError(f"Default dataset not found at {cand}")
        return cand

    cand = Path(data_path).expanduser()
    if cand.exists():
        return cand
    # Try relative to repo root if a relative path was provided from notebooks/
    alt = DEFAULT_DATA_PATH.parent / cand
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Dataset not found. Tried: {cand} and {alt}")


def load_raw(data_path: Optional[str | Path] = None) -> pd.DataFrame:
    """
    Load the raw churn dataset as a DataFrame.
    """
    path = resolve_data_path(data_path)
    return pd.read_csv(path)


def coerce_total_charges(df: pd.DataFrame, column: str = "TotalCharges") -> Tuple[pd.DataFrame, int, int]:
    """
    Coerce TotalCharges to numeric, returning the cleaned DF and counts of NaN introduced/total NaN.
    """
    out = df.copy()
    before_na = out[column].isna().sum()
    out[column] = pd.to_numeric(out[column], errors="coerce")
    after_na = out[column].isna().sum()
    coerced_to_nan = after_na - before_na
    return out, coerced_to_nan, after_na


def drop_zero_tenure(df: pd.DataFrame, column: str = "tenure") -> Tuple[pd.DataFrame, int]:
    """
    Drop rows where tenure is zero (common source of TotalCharges blanks). Returns cleaned DF and count dropped.
    """
    mask = df[column] > 0
    dropped = len(df) - mask.sum()
    return df.loc[mask].copy(), dropped


def missing_summary(df: pd.DataFrame) -> pd.Series:
    """
    Summarize missing values per column.
    """
    return df.isnull().sum()


def stratified_split(
    df: pd.DataFrame,
    target: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Perform a stratified train/test split on the dataframe.
    """
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
