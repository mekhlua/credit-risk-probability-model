"""Score every customer in a CSV of raw transactions.

Usage: python -m src.predict --input transactions.csv --output scores.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data_processing import FEATURES, RAW_COLUMNS, build_customer_features, parse_times


def predict(model, features):
    """Return the probability of 30-day inactivity for each row of features."""
    return model.predict_proba(features[FEATURES])[:, 1]


def score_transactions(model, df):
    """Score customers as of the last transaction in the file."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The file has no transactions")
    features = build_customer_features(df, cutoff=parse_times(df).max())
    return features.assign(inactivity_probability=predict(model, features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="models/model.joblib")
    args = parser.parse_args()

    scored = score_transactions(joblib.load(args.model), pd.read_csv(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output)
    print(f"Scored {len(scored)} customers -> {args.output}")


if __name__ == "__main__":
    main()
