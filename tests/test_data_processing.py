import pandas as pd
import pytest

from src.data_processing import FEATURES, build_customer_features, build_dataset


@pytest.fixture
def small():
    return pd.DataFrame({
        "CustomerId": ["a", "a", "a", "b", "c"],
        "TransactionStartTime": [
            "2019-01-01T08:00:00Z", "2019-01-01T20:00:00Z", "2019-02-20T08:00:00Z",
            "2019-01-05T08:00:00Z", "2019-02-25T08:00:00Z",
        ],
        "Amount": [100, -50, 10, 30, 5],
        "Value": [100, 50, 10, 30, 5],
        "ProductCategory": ["airtime", "tv", "tv", "tv", "tv"],
    })


def test_feature_values(small):
    row = build_customer_features(small, pd.Timestamp("2019-01-11T08:00:00Z")).loc["a"]
    assert row.to_dict() == {
        "days_since_last": 9, "days_since_first": 10, "transaction_count": 2,
        "total_value": 150, "active_days": 1, "category_count": 2, "credit_share": 0.5,
    }


def test_label_comes_from_the_future_window(small):
    X, y = build_dataset(small)
    # a returned later, b did not, and c was unknown at the cutoff.
    assert y.to_dict() == {"a": 0, "b": 1}
    assert list(X.columns) == FEATURES


def test_features_never_use_future_transactions(transactions):
    X, _ = build_dataset(transactions)
    times = pd.to_datetime(transactions["TransactionStartTime"], utc=True)
    cutoff = times.max() - pd.Timedelta(days=30)
    changed = transactions.copy()
    changed.loc[times > cutoff, ["Amount", "Value"]] = 10**9
    pd.testing.assert_frame_equal(X, build_dataset(changed)[0])
