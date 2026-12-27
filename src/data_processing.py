"""Build customer features from the past and an inactivity label from the future."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

WINDOW_DAYS = 30

# One row per customer. The API and predict.py use this same list.
FEATURES = [
    "days_since_last",
    "days_since_first",
    "transaction_count",
    "total_value",
    "active_days",
    "category_count",
    "credit_share",
]
RAW_COLUMNS = ["CustomerId", "TransactionStartTime", "Amount", "Value", "ProductCategory"]
SKEWED = ["transaction_count", "total_value", "active_days"]


def parse_times(df):
    return pd.to_datetime(df["TransactionStartTime"], utc=True)


def build_customer_features(df, cutoff):
    """Summarise each customer using only transactions up to the cutoff."""
    times = parse_times(df)
    past = df.assign(
        time=times, day=times.dt.floor("D"), is_credit=df["Amount"] < 0
    )[times <= cutoff]
    grouped = past.groupby("CustomerId")
    features = pd.DataFrame({
        "days_since_last": (cutoff - grouped["time"].max()).dt.days,
        "days_since_first": (cutoff - grouped["time"].min()).dt.days,
        "transaction_count": grouped.size(),
        "total_value": grouped["Value"].sum(),
        "active_days": grouped["day"].nunique(),
        "category_count": grouped["ProductCategory"].nunique(),
        "credit_share": grouped["is_credit"].mean(),
    })
    return features[FEATURES]


def build_dataset(df, window_days=WINDOW_DAYS):
    """Return (features, label). Label 1 = no transactions in the last window_days."""
    times = parse_times(df)
    cutoff = times.max() - pd.Timedelta(days=window_days)
    features = build_customer_features(df, cutoff)
    active_later = set(df.loc[times > cutoff, "CustomerId"])
    label = pd.Series(
        [int(c not in active_later) for c in features.index],
        index=features.index, name="is_inactive",
    )
    return features, label


def build_preprocessor(columns=None):
    """Scale features, taking logs of the very skewed ones first."""
    columns = columns or FEATURES
    skewed = [c for c in columns if c in SKEWED]
    other = [c for c in columns if c not in SKEWED]
    return ColumnTransformer([
        ("skewed", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), skewed),
        ("other", StandardScaler(), other),
    ])
