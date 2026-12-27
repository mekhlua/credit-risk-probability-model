"""Run with: uvicorn src.api.main:app"""
import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI

from src.api.pydantic_models import CustomerSummary, PredictionResponse
from src.predict import predict as score


@asynccontextmanager
async def lifespan(app):
    path = os.getenv("MODEL_PATH", "models/model.joblib")
    if not os.path.exists(path):
        raise RuntimeError(f"No model at {path}. Run `python -m src.train` first.")
    app.state.model = joblib.load(path)
    yield


app = FastAPI(title="Customer Inactivity API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerSummary):
    probability = score(app.state.model, pd.DataFrame([customer.model_dump()]))[0]
    return PredictionResponse(inactivity_probability=round(float(probability), 4))
