
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import joblib

# Load trained model and scaler
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

app = FastAPI(
    title="FloatChat Anomaly Detection API",
    description="Isolation Forest API for ARGO oceanographic data"
)

class Observation(BaseModel):
    PRES: float
    TEMP: float
    PSAL: float

class PredictionRequest(BaseModel):
    observations: List[Observation]

@app.get("/")
def home():
    return {"message": "FloatChat Anomaly Detection API is running"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": "Isolation Forest"}

@app.post("/predict")
def predict(request: PredictionRequest):

    data = pd.DataFrame([
        obs.model_dump() for obs in request.observations
    ])

    if not np.isfinite(data.to_numpy()).all():
        return {"error": "Input contains invalid numerical values"}

    scaled_data = scaler.transform(data)

    predictions = model.predict(scaled_data)
    scores = model.decision_function(scaled_data)

    results = []

    for i in range(len(data)):
        results.append({
            "PRES": float(data.iloc[i]["PRES"]),
            "TEMP": float(data.iloc[i]["TEMP"]),
            "PSAL": float(data.iloc[i]["PSAL"]),
            "prediction": (
                "Anomaly" if predictions[i] == -1 else "Normal"
            ),
            "anomaly_score": float(scores[i])
        })

    return {
        "total_observations": len(results),
        "anomaly_count": int(np.sum(predictions == -1)),
        "normal_count": int(np.sum(predictions == 1)),
        "results": results
    }
