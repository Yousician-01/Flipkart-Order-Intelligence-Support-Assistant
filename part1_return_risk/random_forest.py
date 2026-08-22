import json
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor

# Paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "orders_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "part1_return_risk" / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# Config

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Data

def load_data():
    """Load features and target."""

    df = pd.read_csv(DATA_PATH)

    X = df.drop(
        columns=[
            "returned",
            "order_id",
        ]
    )

    y = df["returned"]

    return X, y


def split_data(X, y):
    """Create the required stratified 80/20 split."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

# Model Pipeline

def build_pipeline():
    """
    Build the complete preprocessing + Random Forest pipeline.

    Keeping preprocessing inside the pipeline is important because
    GridSearchCV must fit preprocessing independently inside each
    cross-validation fold.
    """

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

# Hyperparameter Search

def build_search(pipeline):
    """Build the required GridSearchCV experiment."""

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [6, 10, None]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='roc_auc',
        cv=cv,
        n_jobs=-1,
        refit=True
    )

# Test Evaluation

def evaluate_model(model, X_test, y_test):
    """Evaluate the selected model on the untouched test set."""

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

# Main

def main():

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("PART 1 — RANDOM FOREST")
    print("-" * 50)

    print("\nDataset:")
    print(f"Total samples:    {len(X):,}")
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples:     {len(X_test):,}")

    print(
        f"\nTrain return rate: "
        f"{y_train.mean() * 100:.2f}%"
    )

    print(
        f"Test return rate:  "
        f"{y_test.mean() * 100:.2f}%"
    )

    # Build pipeline

    pipeline = build_pipeline()

    # Build GridSearchCV

    search = build_search(pipeline)

    print("\nGrid Search:")
    print("n_estimators: [100, 200]")
    print("max_depth: [6, 10, None]")
    print("CV: 5-fold StratifiedKFold")
    print("Scoring: ROC-AUC")
    print("\nStarting GridSearchCV...")

    # Fit

    search.fit(X_train, y_train)

    # Best CV result

    best_cv_roc_auc = float(search.best_score_)

    best_params = search.best_params_

    # Held-out test evaluation

    test_metrics = evaluate_model(search.best_estimator_, X_test, y_test)

    # CV results

    cv_results = pd.DataFrame(search.cv_results_)

    cv_results_path = (OUTPUT_DIR / "random_forest_cv_results.csv")

    cv_results.to_csv(cv_results_path, index=False)

    # Save summary

    results = {
        "model": "RandomForestClassifier",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv": {
            "strategy": "StratifiedKFold",
            "n_splits": 5,
            "shuffle": True,
            "scoring": "roc_auc",
        },
        "grid": {
            "n_estimators": [100, 200],
            "max_depth": [6, 10, None]
        },
        "best_params": best_params,
        "best_cv_roc_auc": best_cv_roc_auc,
        "test_metrics": test_metrics,
    }

    metrics_path = (OUTPUT_DIR / "random_forest_metrics.json")

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Console output

    print("\nBEST RANDOM FOREST")
    print("-" * 50)

    print("\nBest parameters:")

    for parameter, value in best_params.items():
        print(f"  {parameter}: {value}")

    print(
        f"\nBest CV ROC_AUC: "
        f"{best_cv_roc_auc:.4f}"
    )

    print("\nHeld-out test results:")

    print(
        f"Accuracy:  "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{test_metrics['recall']:.4f}"
    )

    print(
        f"F1-score:  "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC:   "
        f"{test_metrics['roc_auc']:.4f}"
    )

    roc_gap = abs(best_cv_roc_auc - test_metrics["roc_auc"])

    print(
        f"\nCV/Test ROC-AUC gap: "
        f"{roc_gap:.4f}"
    )

    print(
        f"\nSaved metrics to:"
        f"\n{metrics_path}"
    )

    print(
        f"\nSaved CV results to:"
        f"\n{cv_results_path}"
    )


if __name__ == "__main__":
    main()    