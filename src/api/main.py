"""Run with: uvicorn src.api.main:app"""
import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI

from src.api.pydantic_models import PredictionResponse, Transaction
from src.predict import predict as score


@asynccontextmanager
async def lifespan(app):
    path = os.getenv("MODEL_PATH", "models/model.joblib")
    if not os.path.exists(path):
        raise RuntimeError(f"No model at {path}. Run `python -m src.train` first.")
    app.state.model = joblib.load(path)
    yield


app = FastAPI(title="Credit Risk API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    scored = score(app.state.model, pd.DataFrame([transaction.model_dump()]))
    return PredictionResponse(risk_probability=round(scored["risk_probability"].iloc[0], 4))
