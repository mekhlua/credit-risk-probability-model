from datetime import datetime

from pydantic import BaseModel, ConfigDict


class Transaction(BaseModel):
    """One raw transaction: the same columns the model was trained on."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "Amount": 1000.0,
        "Value": 1000.0,
        "ProductCategory": "airtime",
        "ChannelId": "ChannelId_3",
        "ProviderId": "ProviderId_6",
        "PricingStrategy": 2,
        "TransactionStartTime": "2019-01-15T10:30:00Z",
    }})

    Amount: float
    Value: float
    ProductCategory: str
    ChannelId: str
    ProviderId: str
    PricingStrategy: int
    TransactionStartTime: datetime


class PredictionResponse(BaseModel):
    risk_probability: float
