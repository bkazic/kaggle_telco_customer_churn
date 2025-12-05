"""
FastAPI app exposing churn prediction.

Endpoints:
- GET /health: basic health check.
- POST /predict: accepts a list of records, returns probabilities and labels.
"""

from __future__ import annotations

from pathlib import Path
import sys
import os
from typing import List, Optional

# Ensure src is on path when running via uvicorn
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn.features import add_features

MODEL_PATH = Path("models/churn_pipeline.joblib")
DEFAULT_THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    customerID: Optional[str] = Field(default=None, description="Optional; ignored if provided.")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train via scripts/train_pipeline.py")
    obj = joblib.load(MODEL_PATH)
    pipeline = obj["pipeline"]
    num_cols = obj["num_cols"]
    cat_cols = obj["cat_cols"]
    return pipeline, num_cols, cat_cols


app = FastAPI(title="Churn Prediction API")

try:
    PIPELINE, NUM_COLS, CAT_COLS = load_model()
    MODEL_LOADED = True
except Exception as exc:  # pragma: no cover
    PIPELINE, NUM_COLS, CAT_COLS = None, None, None
    MODEL_LOADED = False
    MODEL_LOAD_ERROR = str(exc)


@app.get("/health")
def health():
    if not MODEL_LOADED:
        return {"status": "error", "model_loaded": False, "detail": MODEL_LOAD_ERROR}
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(payload: List[CustomerFeatures], threshold: Optional[float] = None):
    if not MODEL_LOADED or PIPELINE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    th = DEFAULT_THRESHOLD if threshold is None else threshold
    df = pd.DataFrame([p.model_dump() for p in payload])
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df = add_features(df)

    missing_cols = set(NUM_COLS + CAT_COLS) - set(df.columns)
    if missing_cols:
        raise HTTPException(status_code=422, detail=f"Missing required columns: {missing_cols}")

    probs = PIPELINE.predict_proba(df)[:, 1]
    labels = (probs >= th).astype(int)
    return {
        "threshold": th,
        "predictions": [{"probability": float(p), "label": int(l)} for p, l in zip(probs, labels)],
    }
