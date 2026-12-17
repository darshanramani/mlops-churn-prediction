
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from app.schemas import CustomerData, PredictionResponse


# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML model for predicting customer churn",
    version="1.0.0"
)


# Locate trained model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "model.joblib"
)


# Load trained model
model = joblib.load(MODEL_PATH)


# Root endpoint
@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API",
        "version": "1.0.0"
    }


# Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True
    }


# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):

    # Convert incoming JSON into DataFrame
    input_data = pd.DataFrame([
        customer.model_dump()
    ])

    # Generate prediction
    prediction = int(model.predict(input_data)[0])

    # Generate churn probability
    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    return {
        "prediction": prediction,
        "churn_probability": round(probability, 4),
        "status": "Churn" if prediction == 1 else "Stay"
    }
