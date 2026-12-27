# Customer Inactivity Model

Predicts which e-commerce customers will make **no transactions in the next 30 days**, using
data from [Xente](https://zindi.africa/competitions/xente-fraud-detection-challenge/data), a
Ugandan platform. It includes a training pipeline, MLflow tracking, a demo page, a FastAPI
service, Docker and tests.

> The project began as a credit risk model. The data has no loan repayments, so this version
> predicts inactivity, an early warning sign, and **does not claim to predict loan default**.

**[Try the live demo](https://customer-inactivity-prediction.streamlit.app)**

![Demo page ranking customers by inactivity risk](docs/demo.png)

## Results

2,710 customers, 62% of whom became inactive. Test scores are on 542 held-out customers.

| Model | CV ROC-AUC | Test ROC-AUC | Test F1 |
|---|---|---|---|
| Baseline (no skill) | 0.500 | 0.500 | 0.765 |
| Days since last transaction only | 0.799 | 0.848 | 0.819 |
| Logistic regression | 0.852 | 0.870 | 0.847 |
| **Random forest (selected)** | **0.871** | **0.875** | **0.849** |

- Days since the last transaction is by far the most important feature.
- Logistic regression is almost as good and easier to explain, so it is a sensible choice where
  decisions must be justified.
- The baseline F1 is high because most customers become inactive. ROC-AUC is the fairer measure.

## What went wrong first

The first version labelled customers with K-Means on recency, frequency and spending, then
predicted that label from single transactions. The same customers appeared in training and test,
which inflated the score. With customers kept separate, test ROC-AUC was only 0.58. One
transaction says too little about a person, so the problem was redesigned.

## How it works

```
|---- about 60 days: build features ----|---- last 30 days: label ----|
                                      cutoff
```

1. **Features** use only transactions up to the cutoff: days since last and first transaction,
   number of transactions, total value, active days, product categories, and share of credits.
2. **Label** is 1 if the customer has no transactions after the cutoff.
3. **Model choice** uses 5-fold cross-validation. The test set is only used for final scores.

## Limitations

- The data covers 90 days and one cutoff date, so results in other seasons are untested.
- Inactivity is not default. Lending decisions would need real repayment data.

## Run it

To try the demo page, no data is needed because the trained model is included:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

To train it yourself, download the training file from
[Zindi](https://zindi.africa/competitions/xente-fraud-detection-challenge/data) and save it as
`data/raw/training.csv`. The data is not included in this repository.

```bash
python -m src.train                     # writes models/model.joblib and models/metrics.json
python -m src.predict --input data/raw/training.csv --output data/predicted/scores.csv
uvicorn src.api.main:app                # docs at http://localhost:8000/docs
```

To run the API in Docker, use `docker compose up --build`.

Example request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "days_since_last": 5, "days_since_first": 45, "transaction_count": 12,
  "total_value": 40000, "active_days": 8, "category_count": 2, "credit_share": 0.4
}'
```

View experiments: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

Run tests: `python -m pytest tests/`

## License

[MIT](LICENSE). The Xente data is not covered and must be downloaded from Zindi.
