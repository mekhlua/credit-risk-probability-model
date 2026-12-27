"""Train the customer inactivity model.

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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.data_processing import build_dataset, build_preprocessor

SEED = 42


def candidate_models(quick=False):
    """Return {name: (pipeline, parameter grid)}."""
    def pipeline(model, columns=None):
        return Pipeline([("features", build_preprocessor(columns)), ("model", model)])

    forest = RandomForestClassifier(n_estimators=20 if quick else 300, random_state=SEED)
    return {
        "baseline": (pipeline(DummyClassifier(strategy="prior")), {}),
        "recency_only": (pipeline(LogisticRegression(), ["days_since_last"]), {}),
        "logreg": (
            pipeline(LogisticRegression(max_iter=1000)),
            {"model__alpha": [1] if quick else [0.1, 1, 10]},
        ),
        "random_forest": (
            pipeline(forest),
            {"model__max_depth": [4] if quick else [4, 6, 8]},
        ),
    }


def evaluate(model, X, y):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "brier": brier_score_loss(y, prob),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }


def train(df, quick=False):
    """Train all candidates and return (best model, report)."""
    X, y = build_dataset(df)
    # One row per customer, so no customer can be on both sides of the split.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    for name, (pipeline, grid) in candidate_models(quick).items():
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=cv)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        results[name] = {
            "params": search.best_params_,
            "cv_roc_auc": search.best_score_,
            "cv_std": search.cv_results_["std_test_score"][search.best_index_],
            **evaluate(search.best_estimator_, X_test, y_test),
        }

    # Choose on cross-validation, so the test score stays an honest final check.
    best = max(results, key=lambda name: results[name]["cv_roc_auc"])
    importance = permutation_importance(
        fitted[best], X_test, y_test, scoring="roc_auc",
        n_repeats=3 if quick else 10, random_state=SEED,
    )
    report = {
        "customers": len(X),
        "test_customers": len(X_test),
        "inactive_rate": float(y.mean()),
        "best_model": best,
        "results": results,
        "importance": dict(zip(X.columns, importance.importances_mean.tolist())),
    }
    return fitted[best], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/training.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--quick", action="store_true", help="small models, for a fast check")
    args = parser.parse_args()

    model, report = train(pd.read_csv(args.data), args.quick)
    best, results = report["best_model"], report["results"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    # MLflow reads MLFLOW_TRACKING_URI if set; otherwise it logs to a local file.
    if not mlflow.is_tracking_uri_set():
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("customer_inactivity")
    for name, result in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(result["params"])
            mlflow.log_metrics({k: v for k, v in result.items() if k != "params"})
            if name == best:
                mlflow.set_tag("selected", "true")
                mlflow.log_artifact(str(model_path))

    table = pd.DataFrame(results).T.drop(columns="params").astype(float).round(3)
    print(f"{report['customers']} customers, {report['inactive_rate']:.1%} inactive")
    print(table.to_string())
    print(pd.Series(report["importance"]).sort_values(ascending=False).round(3).to_string())
    print(f"Best model: {best} -> {model_path}")


if __name__ == "__main__":
    main()
