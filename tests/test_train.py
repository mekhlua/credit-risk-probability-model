import pytest

from src.predict import score_transactions


def test_baseline_has_no_skill(trained):
    assert trained[1]["results"]["baseline"]["roc_auc"] == pytest.approx(0.5)


def test_best_model_is_chosen_by_cross_validation(trained):
    results = trained[1]["results"]
    assert trained[1]["best_model"] == max(results, key=lambda n: results[n]["cv_roc_auc"])


def test_scores_every_customer_once(trained, transactions):
    scored = score_transactions(trained[0], transactions)
    assert len(scored) == transactions["CustomerId"].nunique()
    assert scored["inactivity_probability"].between(0, 1).all()


def test_missing_columns_are_named(trained, transactions):
    with pytest.raises(ValueError, match="Missing columns: Amount"):
        score_transactions(trained[0], transactions.drop(columns="Amount"))
