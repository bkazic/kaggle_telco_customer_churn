from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

# Ensure repo root on path for importing app
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import app

MODEL_PATH = Path("models/churn_pipeline.joblib")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model file missing; run scripts/train_pipeline.py first.")
def test_health():
    client = TestClient(app.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("model_loaded") is True


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model file missing; run scripts/train_pipeline.py first.")
def test_predict():
    client = TestClient(app.app)
    payload = [
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 65.0,
            "TotalCharges": 780.0,
        }
    ]
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "predictions" in data
    pred = data["predictions"][0]
    assert 0.0 <= pred["probability"] <= 1.0
    assert pred["label"] in (0, 1)
