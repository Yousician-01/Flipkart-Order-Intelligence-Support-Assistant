import json
from pathlib import Path

import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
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

# Load and split data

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

def build_baseline():

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                DummyClassifier(
                    strategy="most_frequent",
                ),
            ),
        ]
    )

# Main

def main():

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
    )

    model = build_baseline()

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    metrics = {
        "model": "DummyClassifier",
        "strategy": "most_frequent",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_return_rate": round(
            float(y_train.mean()),
            6,
        ),
        "test_return_rate": round(
            float(y_test.mean()),
            6,
        ),
        "accuracy": round(
            float(
                accuracy_score(
                    y_test,
                    predictions,
                )
            ),
            6,
        ),
        "precision": round(
            float(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            ),
            6,
        ),
        "recall": round(
            float(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            ),
            6,
        ),
        "f1": round(
            float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            ),
            6,
        ),
    }

    output_path = OUTPUT_DIR / "baseline_metrics.json"

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    print("DUMMY CLASSIFIER BASELINE")
    print("=" * 70)

    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"\nSaved metrics to: {output_path}")


if __name__ == "__main__":
    main()