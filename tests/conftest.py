import numpy as np
import pandas as pd
import pytest

from src.train import train


@pytest.fixture(scope="session")
def transactions():
    """Made-up transactions with the Xente columns. Only for checking the code runs."""
    rng = np.random.default_rng(0)
    n = 1500
    customer = (rng.beta(1, 3, n) * 150).astype(int)
    amount = rng.normal(2000, 1500, n).round()
    start = pd.Timestamp("2018-11-15", tz="UTC")
    times = start + pd.to_timedelta(rng.integers(0, 90 * 86400, n), unit="s")
    return pd.DataFrame({
        "TransactionId": [f"TransactionId_{i}" for i in range(n)],
        "CustomerId": [f"CustomerId_{c}" for c in customer],
        "Amount": amount,
        "Value": np.abs(amount),
        "ProductCategory": rng.choice(["airtime", "financial_services", "tv"], n),
        "ChannelId": rng.choice(["ChannelId_2", "ChannelId_3"], n),
        "ProviderId": rng.choice(["ProviderId_4", "ProviderId_6"], n),
        "PricingStrategy": rng.choice([1, 2, 4], n),
        "TransactionStartTime": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
    })


@pytest.fixture(scope="session")
def trained(transactions):
    return train(transactions, quick=True, n_jobs=1)
