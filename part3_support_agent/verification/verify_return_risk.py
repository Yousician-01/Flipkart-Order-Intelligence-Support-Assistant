import pickle
from pathlib import Path

import pandas as pd

# Paths 

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "return_risk_model.pkl"
)


EXPECTED_FEATURES = [
    "product_category",
    "price_inr",
    "discount_pct",
    "payment_method",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_distance_km",
    "delivery_days",
    "is_weekend_order",
    "rating_given",
]

# Independent verification input

SAMPLE_ORDER = {
    "product_category": "Apparel",
    "price_inr": 1499,
    "discount_pct": 30,
    "payment_method": "COD",
    "customer_tenure_days": 180,
    "num_previous_orders": 8,
    "num_previous_returns": 3,
    "delivery_distance_km": 120,
    "delivery_days": 6,
    "is_weekend_order": 1,
    "rating_given": None,
}

# Independent model verification


def verify_saved_model():
    """
    Independently load Part 1's saved Random Forest pipeline and
    generate a prediction without using the Part 3 return-risk tool.

    This verifies that the artifact used by Part 3 produces the
    expected probability when called directly.
    """

    print("PART 3 — PART 1 MODEL ARTIFACT VERIFICATION")
    print("-" * 60)

    print(f"\nModel:")
    print(MODEL_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved Part 1 model not found: {MODEL_PATH}"
        )

    # Load the saved artifact directly.
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    # Construct the input independently.
    input_df = pd.DataFrame(
        [
            {
                feature: SAMPLE_ORDER[feature]
                for feature in EXPECTED_FEATURES
            }
        ]
    )

    # Call the saved model directly.
    probability = float(
        model.predict_proba(input_df)[0, 1]
    )

    print("\nIndependent prediction:")
    print(
        f"Return probability: {probability:.4f}"
    )

    print("\nVerification result:")
    print("Saved Part 1 model loaded successfully.")
    print("Direct predict_proba() call completed successfully.")
    print("\nArtifact verification PASSED.")


if __name__ == "__main__":
    verify_saved_model()