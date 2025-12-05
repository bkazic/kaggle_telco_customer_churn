"""
Train and serialize the churn prediction pipeline.

Usage:
  uv run python scripts/train_pipeline.py
"""

from pathlib import Path
import joblib

from churn.data import load_raw, coerce_total_charges, drop_zero_tenure
from churn.features import add_features, split_features, build_preprocessor
from churn.model import build_models, make_pipelines


def main():
    raw_df = load_raw()
    raw_df, _, _ = coerce_total_charges(raw_df)
    raw_df, _ = drop_zero_tenure(raw_df)

    feat_df = add_features(raw_df)

    X, y, num_cols, cat_cols = split_features(feat_df, target="Churn", drop_cols={"customerID"})

    preproc = build_preprocessor(num_cols=num_cols, cat_cols=cat_cols, sparse_output=False)
    models = build_models()
    logreg = models["LogReg"]
    pipeline = make_pipelines(preproc, {"LogReg": logreg})["LogReg"]

    pipeline.fit(X, y)

    model_obj = {"pipeline": pipeline, "num_cols": num_cols, "cat_cols": cat_cols}
    out_path = Path("models") / "churn_pipeline.joblib"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_obj, out_path)
    print(f"Saved pipeline to {out_path}")


if __name__ == "__main__":
    main()
