from pydantic import BaseModel, ConfigDict, Field, model_validator


class CustomerSummary(BaseModel):
    """A customer's history so far: the same features the model was trained on."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "days_since_last": 5,
        "days_since_first": 45,
        "transaction_count": 12,
        "total_value": 40000,
        "active_days": 8,
        "category_count": 2,
        "credit_share": 0.4,
    }})

    days_since_last: int = Field(ge=0)
    days_since_first: int = Field(ge=0)
    transaction_count: int = Field(ge=1)
    total_value: float = Field(ge=0)
    active_days: int = Field(ge=1)
    category_count: int = Field(ge=1)
    credit_share: float = Field(ge=0, le=1, description="Share of transactions with Amount < 0")

    @model_validator(mode="after")
    def check_consistency(self):
        if self.days_since_first < self.days_since_last:
            raise ValueError("days_since_first cannot be less than days_since_last")
        if max(self.active_days, self.category_count) > self.transaction_count:
            raise ValueError("active_days and category_count cannot exceed transaction_count")
        return self


class PredictionResponse(BaseModel):
    inactivity_probability: float
