"""
FastAPI REST API — Diabetes Prediction Endpoint
=================================================
Production-ready API for real-time diabetes risk prediction.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import settings

app = FastAPI(
    title="Diabetes Risk Prediction API",
    description="Predict diabetes risk using ML models trained on the Pima Indians dataset. "
                "Supports 8 algorithms with SHAP explainability.",
    version="1.0.0",
)


class PatientInput(BaseModel):
    """Patient health metrics for prediction."""
    Pregnancies: float = Field(ge=0, le=20, description="Number of pregnancies")
    Glucose: float = Field(ge=0, le=300, description="Plasma glucose concentration (mg/dL)")
    BloodPressure: float = Field(ge=0, le=200, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(ge=0, le=100, description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(ge=0, le=900, description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(ge=0, le=70, description="Body mass index")
    DiabetesPedigreeFunction: float = Field(ge=0, le=3, description="Diabetes pedigree function")
    Age: float = Field(ge=18, le=100, description="Age in years")

    model_config = {"json_schema_extra": {
        "examples": [{
            "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72,
            "SkinThickness": 35, "Insulin": 0, "BMI": 33.6,
            "DiabetesPedigreeFunction": 0.627, "Age": 50,
        }]
    }}


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    risk_color: str
    recommendations: list[str]
    model_used: str


# Load model and scaler on startup
model = None
scaler = None


@app.on_event("startup")
def load_artifacts():
    global model, scaler
    if os.path.exists(settings.best_model_path):
        model = joblib.load(settings.best_model_path)
    if os.path.exists(settings.scaler_path):
        scaler = joblib.load(settings.scaler_path)


def _compute_engineered_features(data: dict) -> np.ndarray:
    """Compute engineered features to match training pipeline."""
    # BMI category
    bmi = data["BMI"]
    if bmi <= 18.5:
        bmi_cat = 0
    elif bmi <= 25:
        bmi_cat = 1
    elif bmi <= 30:
        bmi_cat = 2
    else:
        bmi_cat = 3

    # Glucose category
    glucose = data["Glucose"]
    if glucose <= 99:
        glucose_cat = 0
    elif glucose <= 126:
        glucose_cat = 1
    else:
        glucose_cat = 2

    # Age group
    age = data["Age"]
    if age <= 30:
        age_group = 0
    elif age <= 45:
        age_group = 1
    elif age <= 60:
        age_group = 2
    else:
        age_group = 3

    insulin_glucose_ratio = data["Insulin"] / (data["Glucose"] + 1)
    high_pregnancies = 1.0 if data["Pregnancies"] >= 6 else 0.0

    features = [
        data["Pregnancies"], data["Glucose"], data["BloodPressure"],
        data["SkinThickness"], data["Insulin"], data["BMI"],
        data["DiabetesPedigreeFunction"], data["Age"],
        bmi_cat, glucose_cat, age_group,
        insulin_glucose_ratio, high_pregnancies,
    ]
    return np.array([features])


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not trained yet. Train via the Streamlit UI first.")

    features = _compute_engineered_features(patient.model_dump())

    if scaler is not None:
        features = scaler.transform(features)

    probability = float(model.predict_proba(features)[0][1])
    prediction = int(probability >= 0.5)

    # Risk level
    if probability < settings.low_risk_threshold:
        risk_level, risk_color = "Low Risk", "#10b981"
        recommendations = [
            "Maintain a balanced diet and regular exercise.",
            "Continue annual health check-ups.",
        ]
    elif probability < settings.moderate_risk_threshold:
        risk_level, risk_color = "Moderate Risk", "#f59e0b"
        recommendations = [
            "Consult your healthcare provider.",
            "Reduce sugar and refined carbohydrate intake.",
            "Increase physical activity to 150+ min/week.",
        ]
    else:
        risk_level, risk_color = "High Risk", "#ef4444"
        recommendations = [
            "Consult an endocrinologist immediately.",
            "Get an HbA1c and comprehensive metabolic panel.",
            "Implement strict dietary changes under medical guidance.",
        ]

    return PredictionResponse(
        prediction=prediction,
        probability=round(probability, 4),
        risk_level=risk_level,
        risk_color=risk_color,
        recommendations=recommendations,
        model_used=type(model).__name__,
    )
