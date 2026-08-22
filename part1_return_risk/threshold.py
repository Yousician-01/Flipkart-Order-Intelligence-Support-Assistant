from pathlib import Path

import json

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor

# Paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "orders_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "part1_return_risk" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


THRESHOLD_RESULTS_PATH = (
    OUTPUT_DIR / "random_forest_threshold_metrics.csv"
)

THRESHOLD_SUMMARY_PATH = (
    OUTPUT_DIR / "random_forest_threshold.json"
)


#Config

RANDOM_STATE = 42
TEST_SIZE = 0.20

BEST_N_ESTIMATORS = 100
BEST_MAX_DEPTH = 6

THRESHOLD_START = 0.10
THRESHOLD_END = 0.90
THRESHOLD_STEP = 0.02

# Load data

def load_data():
    """Load the generated order dataset."""

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["returned"])
    y = df["returned"]

    return X, y

# Test / Train Split

def split_data(X, y):
    """Create the same stratified 80/20 split used throughout Part 1."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

# Build random forest pipeline

def build_random_forest_pipeline():
    """
    Build the exact winning Random Forest pipeline.

    The preprocessing pipeline is kept identical to the one used
    during Random Forest model selection.
    """

    preprocessor = build_preprocessor()

    classifier = RandomForestClassifier(
        n_estimators=BEST_N_ESTIMATORS,
        max_depth=BEST_MAX_DEPTH,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return pipeline

# Threshold sweep

def threshold_sweep(y_true, probabilities):
    """
    Evaluate the Random Forest across thresholds from 0.10 to 0.90.

    The selected threshold is the one that maximizes F1-score for
    the returned=1 class.
    """

    thresholds = np.round(
        np.arange(
            THRESHOLD_START,
            THRESHOLD_END + THRESHOLD_STEP / 2,
            THRESHOLD_STEP,
        ),
        2,
    )

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_true,
            predictions,
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        results.append(
            {
                "threshold": float(threshold),
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )

    results_df = pd.DataFrame(results)

    # Select maximum F1.
    
    # In case of an exact tie, prefer the lower threshold because
    # the lower threshold favors recall, which is the risk-sensitive
    # direction for return detection.
    best_row = (
        results_df
        .sort_values(
            by=["f1", "threshold"],
            ascending=[False, True],
        )
        .iloc[0]
    )

    return results_df, best_row


# main

def main():

    print("PART 1 — RANDOM FOREST THRESHOLD OPTIMIZATION")
    print("-" * 70)

    #Load data

    X, y = load_data()

    print("\nDataset:")
    print(f"Total samples:    {len(X):,}")

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = split_data(X, y)

    print(f"Training samples:  {len(X_train):,}")
    print(f"Test samples:      {len(X_test):,}")

    print(
        f"Train return rate: {y_train.mean():.2%}"
    )

    print(
        f"Test return rate:  {y_test.mean():.2%}"
    )

    # Build winning Random Forest

    print("\nWINNING RANDOM FOREST")
    print("-" * 70)

    print(
        f"\nn_estimators: {BEST_N_ESTIMATORS}"
    )

    print(
        f"max_depth:    {BEST_MAX_DEPTH}"
    )

    print(
        f"class_weight: balanced"
    )

    pipeline = build_random_forest_pipeline()

    print("\nTraining Random Forest...")

    pipeline.fit(
        X_train,
        y_train,
    )

    print("Model trained successfully.")

    # Get Probabilities

    print("\nGenerating Random Forest test probabilities...")

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    test_roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    print(
        f"Test ROC-AUC: {test_roc_auc:.4f}"
    )

    # Threshold sweep

    print("RANDOM FOREST THRESHOLD SWEEP")
    print("-" * 70)

    print(
        "\nThreshold range: "
        f"{THRESHOLD_START:.2f} → {THRESHOLD_END:.2f}"
    )

    print(
        f"Step size: {THRESHOLD_STEP:.2f}"
    )

    print(
        "\nSelection metric: F1-score"
    )

    results_df, best_row = threshold_sweep(
        y_test,
        probabilities,
    )

    # Top Thresholds

    print("\nTOP F1 THRESHOLDS")
    print("-" * 70)

    top_results = (
        results_df
        .sort_values(
            by="f1",
            ascending=False,
        )
        .head(10)
    )

    print(
        top_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # Selected threshold

    selected_threshold = float(
        best_row["threshold"]
    )

    selected_accuracy = float(
        best_row["accuracy"]
    )

    selected_precision = float(
        best_row["precision"]
    )

    selected_recall = float(
        best_row["recall"]
    )

    selected_f1 = float(
        best_row["f1"]
    )

    print("\nSELECTED RANDOM FOREST THRESHOLD")
    print("-" * 70)

    print(
        f"\nt*_rf:      {selected_threshold:.2f}"
    )

    print(
        f"Accuracy:   {selected_accuracy:.4f}"
    )

    print(
        f"Precision:  {selected_precision:.4f}"
    )

    print(
        f"Recall:     {selected_recall:.4f}"
    )

    print(
        f"F1-score:   {selected_f1:.4f}"
    )

    # Save complete threshold sweep

    results_df.to_csv(
        THRESHOLD_RESULTS_PATH,
        index=False,
    )

    # Save selected threshold

    threshold_summary = {
        "model": "RandomForestClassifier",
        "n_estimators": BEST_N_ESTIMATORS,
        "max_depth": BEST_MAX_DEPTH,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "test_roc_auc": float(test_roc_auc),
        "threshold_start": THRESHOLD_START,
        "threshold_end": THRESHOLD_END,
        "threshold_step": THRESHOLD_STEP,
        "selection_metric": "f1",
        "selected_threshold": selected_threshold,
        "accuracy": selected_accuracy,
        "precision": selected_precision,
        "recall": selected_recall,
        "f1": selected_f1,
    }

    with open(
        THRESHOLD_SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            threshold_summary,
            f,
            indent=4,
        )

    # Final Output

    print("\nTHRESHOLD ARTIFACTS")
    print("-" * 70)

    print(
        "\nSaved threshold sweep to:"
    )

    print(
        THRESHOLD_RESULTS_PATH
    )

    print(
        "\nSaved RF threshold summary to:"
    )

    print(
        THRESHOLD_SUMMARY_PATH
    )


    print("\nRANDOM FOREST THRESHOLD OPTIMIZATION COMPLETE")



if __name__ == "__main__":
    main()