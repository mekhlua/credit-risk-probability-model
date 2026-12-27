"""Demo page. Run with: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.pydantic_models import CustomerSummary  # noqa: E402
from src.data_processing import RAW_COLUMNS  # noqa: E402
from src.predict import predict, score_transactions  # noqa: E402

AVERAGE_RATE = 0.62  # share of customers who became inactive in the training data


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.joblib")


def sample_transactions():
    """Made-up transactions, so visitors can try the page without a file."""
    rng = np.random.default_rng(7)
    n = 400
    amount = rng.lognormal(7, 1, n).round() * rng.choice([1, -1], n, p=[0.6, 0.4])
    times = pd.Timestamp("2019-01-01", tz="UTC") + pd.to_timedelta(
        rng.integers(0, 60 * 24 * 60, n), unit="min"
    )
    return pd.DataFrame({
        "CustomerId": [f"Customer {i}" for i in (rng.beta(1, 3, n) * 60).astype(int) + 1],
        "TransactionStartTime": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "Amount": amount,
        "Value": np.abs(amount),
        "ProductCategory": rng.choice(["airtime", "financial_services", "tv"], n),
    })


def one_customer(model):
    result = st.container()  # filled last, shown first
    left, right = st.columns(2, gap="large")
    with left:
        last = st.slider("Days since last transaction", 0, 60, 5)
        first = st.slider("Days since first transaction", 0, 60, 45)
        count = st.number_input("Number of transactions", 1, 5000, 12)
        active_days = st.number_input("Days with at least one transaction", 1, 61, 8)
    with right:
        value = st.number_input("Total value (UGX)", 0, 1_000_000_000, 40_000, step=1000)
        categories = st.number_input("Product categories used", 1, 9, 2)
        credit = st.slider("Share of transactions that are credits (%)", 0, 100, 40)
    with result:
        try:
            customer = CustomerSummary(
                days_since_last=last, days_since_first=first, transaction_count=count,
                total_value=value, active_days=active_days, category_count=categories,
                credit_share=credit / 100,
            )
        except ValidationError as error:
            message = error.errors()[0]["msg"].removeprefix("Value error, ")
            for field, label in {
                "days_since_first": "Days since first transaction",
                "days_since_last": "days since last transaction",
                "active_days": "Active days",
                "category_count": "product categories",
                "transaction_count": "the number of transactions",
            }.items():
                message = message.replace(field, label)
            st.warning(f"These details don't fit together. {message}.")
            return
        risk = float(predict(model, pd.DataFrame([customer.model_dump()]))[0])
        st.metric("Chance of no transactions in the next 30 days", f"{risk:.0%}")
        st.progress(risk)
        comparison = "above" if risk > AVERAGE_RATE else "below"
        st.write(f"This is {comparison} the {AVERAGE_RATE:.0%} average in the training data.")


def many_customers(model):
    st.write("Upload raw transactions to rank customers by risk, or try made-up data.")
    st.caption(f"Required columns: {', '.join(RAW_COLUMNS)}. About 60 days of history works best.")
    upload = st.file_uploader("Transactions CSV", type="csv")
    use_sample = st.toggle("Use made-up sample data", disabled=upload is not None)
    if upload is None and not use_sample:
        return
    try:
        df = pd.read_csv(upload) if upload is not None else sample_transactions()
        scored = score_transactions(model, df)
    except (ValueError, TypeError) as error:
        st.error(f"This file could not be scored. {error}")
        return

    scored = scored.sort_values("inactivity_probability", ascending=False)
    likely = int((scored["inactivity_probability"] >= 0.5).sum())
    st.write(f"**{likely} of {len(scored)} customers** are more likely than not to go inactive.")
    table = scored.reset_index()[[
        "CustomerId", "inactivity_probability", "days_since_last", "transaction_count",
        "total_value",
    ]]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "CustomerId": "Customer",
        "inactivity_probability": st.column_config.ProgressColumn(
            "Inactivity risk", format="percent", min_value=0, max_value=1),
        "days_since_last": "Days since last",
        "transaction_count": "Transactions",
        "total_value": st.column_config.NumberColumn("Total value (UGX)", format="localized"),
    })
    st.download_button("Download scores", scored.to_csv(), "scores.csv", "text/csv")


def main():
    st.set_page_config(page_title="Customer Inactivity", layout="centered")
    st.title("Which customers are about to go quiet?")
    st.write("Estimates the chance that a customer makes no transactions in the next 30 days.")
    model = load_model()
    single, batch = st.tabs(["One customer", "Many customers"])
    with single:
        one_customer(model)
    with batch:
        many_customers(model)
    st.divider()
    st.caption(
        "Random forest trained on Xente e-commerce data from 2018 to 2019. ROC-AUC is 0.875 on "
        "held-out customers. It predicts inactivity, not loan default."
    )


main()
