# Credit Risk Probability Model

Estimates how likely a customer is to be high risk, using e-commerce transactions from
[Xente](https://zindi.africa/competitions/xente-fraud-detection-challenge/data), a Ugandan
platform. It includes a training pipeline, MLflow tracking, a FastAPI service, Docker and tests.

## Results

Trained on 95,662 transactions from 3,742 customers. Scores are on held-out customers.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Baseline (no skill) | 0.500 | 0.500 | 0.116 |
| Logistic regression | 0.558 | 0.477 | 0.140 |
| **Random forest (selected)** | **0.595** | **0.581** | **0.153** |

**This is a weak model.** At a 0.5 threshold it finds only about 1% of high-risk transactions.
A single transaction says little about a customer. An earlier version split the data by
transaction, so the same customers appeared in training and test, which made scores look better
than they were.

**Next step:** use each customer's past behaviour to predict whether they become inactive in a
later time window.

## How it works

1. **Proxy label.** The data has no "default" column. Customers are grouped by Recency,
   Frequency and Monetary value (RFM) with K-Means, and the least engaged group is
   labelled high risk.
2. **Features.** Amount, value, product category, channel, provider, pricing strategy, hour
   and day of week. Customer totals and transaction month are left out because they would
   reveal the label.
3. **Split by customer.** No customer appears in both the training and test data.
4. **Model choice.** A no-skill baseline, logistic regression and random forest are compared
   with cross-validation. The test set is only used for the final scores.

## Limitations

- The label measures low engagement, **not real loan default**. Real repayment data would be
  needed before using this for lending decisions.
- K-Means labels are computed from all customers, so test scores show how well the model
  recovers this proxy, not how well it predicts future default.

## Run it

Download the training file from
[Zindi](https://zindi.africa/competitions/xente-fraud-detection-challenge/data) and save it as
`data/raw/training.csv`. The data is not included in this repository.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.train                     # writes models/model.joblib and models/metrics.json
python -m src.predict --input data/raw/training.csv --output data/predicted/scores.csv
uvicorn src.api.main:app                # docs at http://localhost:8000/docs
```

To run the API in Docker, train first, then use `docker compose up --build`.

Example request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Amount": 1000, "Value": 1000, "ProductCategory": "airtime",
  "ChannelId": "ChannelId_3", "ProviderId": "ProviderId_6",
  "PricingStrategy": 2, "TransactionStartTime": "2019-01-15T10:30:00Z"
}'
```

View experiments: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

Run tests: `python -m pytest tests/`

## Why interpretability matters

Basel II expects banks to measure risk carefully and explain their models. Logistic regression
is easier to explain and audit; a random forest can be more accurate but is harder to justify.
This project compares both.
