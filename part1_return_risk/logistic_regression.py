import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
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

# Configuration

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Data

def load_data():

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

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

# Model

def build_model():

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=1000,
                ),
            ),
        ]
    )

# Metric helper

def calculate_metrics(
    y_true,
    predictions,
):

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
    }

# Threshold analysis

def threshold_sweep(
    y_true,
    probabilities,
):

    results = []

    thresholds = np.arange(
        0.10,
        0.901,
        0.02,
    )

    for threshold in thresholds:

        threshold = round(
            float(threshold),
            2,
        )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            y_true,
            predictions,
        )

        results.append(
            {
                "threshold": threshold,
                **metrics,
            }
        )

    return pd.DataFrame(results)

# Main

def main():

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
    )

    model = build_model()

    model.fit(
        X_train,
        y_train,
    )

    # Default threshold

    default_predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    default_metrics = calculate_metrics(
        y_test,
        default_predictions,
    )

    default_metrics["roc_auc"] = float(
        roc_auc_score(
            y_test,
            probabilities,
        )
    )

    # Threshold sweep

    threshold_results = threshold_sweep(
        y_test,
        probabilities,
    )

    best_row = threshold_results.loc[
        threshold_results["f1"].idxmax()
    ]

    best_threshold = float(
        best_row["threshold"]
    )

    optimized_metrics = {
        "threshold": best_threshold,
        "accuracy": float(
            best_row["accuracy"]
        ),
        "precision": float(
            best_row["precision"]
        ),
        "recall": float(
            best_row["recall"]
        ),
        "f1": float(
            best_row["f1"]
        ),
    }

    # Save threshold results

    threshold_path = (
        OUTPUT_DIR
        / "threshold_results.csv"
    )

    threshold_results.to_csv(
        threshold_path,
        index=False,
    )

    # Save Logistic Regression metrics

    results = {
        "model": "LogisticRegression",
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_return_rate": float(
            y_train.mean()
        ),
        "test_return_rate": float(
            y_test.mean()
        ),
        "default_threshold": {
            "threshold": 0.50,
            **default_metrics,
        },
        "optimized_threshold": optimized_metrics,
    }

    metrics_path = (
        OUTPUT_DIR
        / "logistic_metrics.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    # Console report

    print("LOGISTIC REGRESSION")
    print("=" * 70)

    print("\nDefault threshold: 0.50")

    print(
        f"Accuracy:  "
        f"{default_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{default_metrics['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{default_metrics['recall']:.4f}"
    )

    print(
        f"F1-score:  "
        f"{default_metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC:   "
        f"{default_metrics['roc_auc']:.4f}"
    )

    print("\n" + "-" * 70)
    print("F1-MAXIMIZING THRESHOLD")
    print("-" * 70)

    print(
        f"Threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"Accuracy:  "
        f"{optimized_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{optimized_metrics['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{optimized_metrics['recall']:.4f}"
    )

    print(
        f"F1-score:  "
        f"{optimized_metrics['f1']:.4f}"
    )

    print(
        f"\nSaved metrics to: "
        f"{metrics_path}"
    )

    print(
        f"Saved threshold results to: "
        f"{threshold_path}"
    )


if __name__ == "__main__":
    main()