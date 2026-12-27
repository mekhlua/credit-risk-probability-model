import pandas as pd

from src.data_processing import assign_high_risk, build_pipeline, compute_rfm


def test_compute_rfm_values():
    df = pd.DataFrame({
        "CustomerId": [1, 1, 2],
        "TransactionStartTime": ["2023-01-01", "2023-01-10", "2023-01-05"],
        "TransactionId": [101, 102, 103],
        "Amount": [100, 200, 300],
    })
    rfm = compute_rfm(df, "2023-01-15")
    assert rfm.loc[1].to_dict() == {"Recency": 5, "Frequency": 2, "Monetary": 300}
    assert rfm.loc[2].to_dict() == {"Recency": 10, "Frequency": 1, "Monetary": 300}


def test_default_snapshot_is_day_after_last_transaction(transactions):
    assert compute_rfm(transactions)["Recency"].min() == 0


def test_least_engaged_customers_are_high_risk():
    rfm = pd.DataFrame({
        "Recency": [1, 2, 40, 42, 88, 90],
        "Frequency": [50, 52, 20, 22, 1, 2],
        "Monetary": [9000, 9100, 4000, 4100, 100, 120],
    }, index=list("abcdef"))
    result = assign_high_risk(rfm)
    assert list(result.index[result["is_high_risk"] == 1]) == ["e", "f"]


def test_pipeline_handles_unseen_category(transactions):
    pipeline = build_pipeline().fit(transactions)
    new = transactions.head(1).assign(ProductCategory="never_seen")
    assert pipeline.transform(new).shape[0] == 1
