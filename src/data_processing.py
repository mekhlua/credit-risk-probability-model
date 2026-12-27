"""Feature pipeline and proxy-label construction."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Raw columns the model needs. The API and predict.py use this same list.
RAW_FEATURES = [
    "Amount",
    "Value",
    "ProductCategory",
    "ChannelId",
    "ProviderId",
    "PricingStrategy",
    "TransactionStartTime",
]
NUM_FEATURES = ["Amount", "Value", "txn_hour", "txn_dayofweek"]
CAT_FEATURES = ["ProductCategory", "ChannelId", "ProviderId", "PricingStrategy"]


class DateFeatures(BaseEstimator, TransformerMixin):
    """Turn TransactionStartTime into hour and day of week.

    Month and year are left out on purpose: they reveal how recent the
    transaction is, and recency is part of the label definition.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        times = pd.to_datetime(X["TransactionStartTime"], utc=True)
        X["txn_hour"] = times.dt.hour
        X["txn_dayofweek"] = times.dt.day_of_week
        return X


def build_pipeline():
    """Build the (unfitted) preprocessing pipeline."""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, NUM_FEATURES),
        ("cat", cat_pipeline, CAT_FEATURES),
    ])
    return Pipeline([
        ("date_features", DateFeatures()),
        ("preprocessor", preprocessor),
    ])


def get_snapshot_date(df):
    """Return the day after the last transaction."""
    times = pd.to_datetime(df["TransactionStartTime"], utc=True)
    return times.max().normalize() + pd.Timedelta(days=1)


def compute_rfm(df, snapshot_date=None):
    """Compute Recency, Frequency and Monetary value for each customer."""
    if snapshot_date is None:
        snapshot_date = get_snapshot_date(df)
    snapshot_date = pd.to_datetime(snapshot_date, utc=True)
    df = df.assign(
        TransactionStartTime=pd.to_datetime(df["TransactionStartTime"], utc=True)
    )
    rfm = df.groupby("CustomerId").agg(
        last_seen=("TransactionStartTime", "max"),
        Frequency=("TransactionId", "count"),
        Monetary=("Amount", "sum"),
    )
    rfm.insert(0, "Recency", (snapshot_date - rfm.pop("last_seen")).dt.days)
    return rfm


def assign_high_risk(rfm, n_clusters=3, random_state=42):
    """Label the least engaged customer cluster as high risk (proxy label)."""
    columns = ["Recency", "Frequency", "Monetary"]
    scaled = pd.DataFrame(
        StandardScaler().fit_transform(rfm[columns]), index=rfm.index, columns=columns
    )
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(scaled)

    # Compare on the scaled values, so that Monetary does not drown the others.
    centers = scaled.groupby(clusters).mean()
    engagement = centers["Frequency"] + centers["Monetary"] - centers["Recency"]
    high_risk_cluster = engagement.idxmin()

    return pd.DataFrame(
        {"is_high_risk": (clusters == high_risk_cluster).astype(int), "cluster": clusters},
        index=rfm.index,
    )
