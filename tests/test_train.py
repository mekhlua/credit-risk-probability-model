import pandas as pd
import pytest

from src.data_processing import assign_high_risk, compute_rfm
from src.predict import predict
from src.train import split_by_customer


def test_no_customer_in_both_train_and_test(transactions):
    groups = transactions["CustomerId"]
    y = groups.map(assign_high_risk(compute_rfm(transactions))["is_high_risk"])
    train_idx, test_idx = split_by_customer(transactions, y, groups)
    assert not set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])


def test_baseline_has_no_skill(trained):
    _, results, _ = trained
    assert results["baseline"]["roc_auc"] == pytest.approx(0.5)


def test_predict_adds_probabilities(trained, transactions):
    scored = predict(trained[0], transactions)
    assert scored["risk_probability"].between(0, 1).all()


def test_predict_reports_missing_columns(trained):
    with pytest.raises(ValueError, match="Missing columns"):
        predict(trained[0], pd.DataFrame({"Amount": [1.0]}))
