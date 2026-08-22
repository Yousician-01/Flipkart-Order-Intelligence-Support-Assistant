import pickle
import json
from pathlib import Path

import pandas as pd 

from random_forest import build_pipeline, build_search, split_data

# Paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "orders_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "return_risk_model.pkl"
THRESHOLD_PATH = PROJECT_ROOT / "part1_return_risk" / "outputs" / "random_forest_threshold.json"

# Config

RANDOM_STATE = 42

# Main

def main():
    print("PART 1 - Final Return Risk Model")
    print("-" * 50)

    # Load dataset

    df = pd.read_csv(DATA_PATH)

    X = df.drop(
        columns=[
            "returned",
            "order_id",
        ]
    )

    y = df["returned"]

    X_train, X_test, y_train, y_test = (split_data(X, y))

    print(
        f"\nTraining samples: "
        f"{len(X_train):,}"
    )

    print(
        f"Test samples: "
        f"{len(X_test):,}"
    )

    # Reproduce the validated GridSearchCV

    pipeline = build_pipeline()

    search = build_search(pipeline)

    print(
        "\nTraining final model using "
        "the validated Random Forest configuration..."
    )

    search.fit(X_train, y_train)

    best_model = (search.best_estimator_)

    # Load the RF operating threshold selected during
    # the dedicated Random Forest threshold sweep.

    with THRESHOLD_PATH.open("r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    rf_threshold = threshold_config["selected_threshold"]

    print(
        f"\nRF operating threshold (t*_rf): "
        f"{rf_threshold:.2f}"
    )

    # Verify that the saved threshold belongs to the
    # current Random Forest probability scale.

    test_probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= rf_threshold
    ).astype(int)

    print(
        "\nRF threshold verification:"
    )

    print(
        f"Threshold: {rf_threshold:.2f}"
    )

    print(
        f"Predicted returns: "
        f"{test_predictions.sum():,}"
    )

    # Save complete Pipeline 

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with MODEL_PATH.open("wb") as file:
        pickle.dump(best_model,file)

    # Verification

    print("FINAL MODEL")
    print("-" * 50)

    print(f"\nBest parameters:")

    for parameter, value in (search.best_params_.items()):
        print(f"{parameter}: {value}")

    print(
        f"\nBest CV ROC-AUC: "
        f"{search.best_score_:.4f}"
    )

    print(
        f"\nModel saved to:"
        f"\n{MODEL_PATH}"
    )

    # Reload verification

    with MODEL_PATH.open("rb") as file:
        loaded_model = pickle.load(file)

    predictions = (loaded_model.predict(X_test.head(5)))

    probabilities = (loaded_model.predict_proba(X_test.head(5))[:, 1])

    print("\nReload verification:")
    print(
        f"Predictions: "
        f"{predictions.tolist()}"
    )
    print(
        "Probabilities: "
        f"{probabilities.tolist()}"
    )
    print("\nModel serialization verified successfully.")

if __name__ == "__main__":
    main()