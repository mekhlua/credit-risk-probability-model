"""Score a CSV of transactions.

Usage: python -m src.predict --input new.csv --output predictions.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data_processing import RAW_FEATURES


def predict(model, df):
    """Return a copy of df with a risk_probability column."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df.assign(risk_probability=model.predict_proba(df[RAW_FEATURES])[:, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="models/model.joblib")
    args = parser.parse_args()

    scored = predict(joblib.load(args.model), pd.read_csv(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored)} rows -> {args.output}")


if __name__ == "__main__":
    main()
