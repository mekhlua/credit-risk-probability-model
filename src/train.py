"""Train the credit risk model.

Usage: python -m src.train --data data/raw/training.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.data_processing import RAW_FEATURES, assign_high_risk, build_pipeline, compute_rfm

SEED = 42


def candidate_models(quick=False, n_jobs=1):
    """Return {name: (estimator, parameter grid)}."""
    models = {
        "baseline": (DummyClassifier(strategy="prior"), {}),
        "logreg": (LogisticRegression(max_iter=1000), {"model__alpha": [0.1, 1, 10]}),
        "random_forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=n_jobs),
            {"model__n_estimators": [200], "model__max_depth": [5, 10]},
        ),
    }
    if quick:
        models["logreg"][1]["model__alpha"] = [1]
        models["random_forest"][1].update(model__n_estimators=[20], model__max_depth=[5])
    return models


def split_by_customer(X, y, groups):
    """Hold out about 20% of the data, with no customer on both sides."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return next(splitter.split(X, y, groups))


def evaluate(model, X, y):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }


def train(df, quick=False, n_jobs=2):
    """Train all candidates. Return (best model, results per candidate, best name)."""
    labels = assign_high_risk(compute_rfm(df))
    print("Customers per class:", labels["is_high_risk"].value_counts().to_dict())
    y = df["CustomerId"].map(labels["is_high_risk"])
    X, groups = df[RAW_FEATURES], df["CustomerId"]

    train_idx, test_idx = split_by_customer(X, y, groups)
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    # Computed once and reused, so every model is compared on the same folds.
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(splitter.split(X_train, y_train, groups.iloc[train_idx]))

    results, fitted = {}, {}
    for name, (estimator, grid) in candidate_models(quick, n_jobs).items():
        # Preprocessing is inside the pipeline, so it only ever learns from training data.
        pipeline = Pipeline([("features", build_pipeline()), ("model", estimator)])
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=folds)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        results[name] = {
            "params": search.best_params_,
            "cv_roc_auc": search.best_score_,
            **evaluate(search.best_estimator_, X.iloc[test_idx], y.iloc[test_idx]),
        }

    # Choose on cross-validation, so the test score stays an honest final check.
    best = max(results, key=lambda name: results[name]["cv_roc_auc"])
    return fitted[best], results, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/training.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--quick", action="store_true", help="small models, for a fast check")
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()

    model, results, best = train(pd.read_csv(args.data), args.quick, args.n_jobs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps({"best_model": best, "results": results}, indent=2))

    # MLflow reads MLFLOW_TRACKING_URI if set; otherwise it logs to a local file.
    if not mlflow.is_tracking_uri_set():
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("credit_risk_experiment")
    for name, result in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(result["params"])
            mlflow.log_metrics({k: v for k, v in result.items() if k != "params"})
            if name == best:
                mlflow.set_tag("selected", "true")
                mlflow.log_artifact(str(model_path))

    table = pd.DataFrame(results).T.drop(columns="params").astype(float).round(4)
    print(table.to_string())
    print(f"Best model: {best} -> {model_path}")


if __name__ == "__main__":
    main()
