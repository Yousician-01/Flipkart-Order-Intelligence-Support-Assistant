import pickle
from pathlib import Path

import pandas as pd

# Paths

PART3_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_ROOT.parent
MODEL_PATH = (PROJECT_ROOT / "models" / "return_risk_model.pkl")

# Part 1 Random Forest threshold

T_RF = 0.46

MEDIUM_HIGH_OFFSET = 0.15

HIGH_THRESHOLD = T_RF + MEDIUM_HIGH_OFFSET

# Expected model features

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

# Model loading

def load_return_risk_model():
    """
    Load Part 1's serialized Random Forest pipeline.

    The artifact contains both preprocessing and the trained
    Random Forest classifier.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Return-risk model not found: {MODEL_PATH}"
        )

    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)

# Risk bucket

def get_risk_bucket(probability: float) -> str:
    """
    Convert return probability into a risk bucket.

    Thresholds are anchored to Part 1's Random Forest
    F1-maximizing threshold:

        t*_rf = 0.46

    Low:
        probability < 0.46

    Medium:
        0.46 <= probability < 0.61

    High:
        probability >= 0.61
    """

    if probability < T_RF:
        return "Low"

    if probability >= HIGH_THRESHOLD:
        return "High"

    return "Medium"

# Public tool

def check_return_risk(order_features: dict) -> dict:
    """
    Predict return probability and risk bucket for an order.

    Parameters:
    order_features : dict
        Order features expected by Part 1's trained model.

    Returns:
    dict
        {
            "return_probability": float,
            "risk_bucket": str
        }
    """

    if not isinstance(order_features, dict):
        raise TypeError(
            "order_features must be a dictionary."
        )

    missing_features = [
        feature
        for feature in EXPECTED_FEATURES
        if feature not in order_features
    ]

    if missing_features:
        raise ValueError(
            "Missing required order features: "
            + ", ".join(missing_features)
        )

    unexpected_features = [
        feature
        for feature in order_features
        if feature not in EXPECTED_FEATURES
    ]

    if unexpected_features:
        raise ValueError(
            "Unexpected order features: "
            + ", ".join(unexpected_features)
        )

    # Preserve the exact feature ordering expected by Part 1.
    input_df = pd.DataFrame(
        [
            {
                feature: order_features[feature]
                for feature in EXPECTED_FEATURES
            }
        ]
    )

    model = load_return_risk_model()

    probability = float(
        model.predict_proba(input_df)[0, 1]
    )

    risk_bucket = get_risk_bucket(
        probability
    )

    return {
        "return_probability": probability,
        "risk_bucket": risk_bucket,
    }

# Verification

if __name__ == "__main__":

    print("PART 3 — RETURN RISK TOOL")
    print("-" * 50)

    print(f"Model:     {MODEL_PATH}")
    print(f"t*_rf:     {T_RF:.2f}")
    print(
        f"High cut:  {HIGH_THRESHOLD:.2f}"
    )

    sample_order = {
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

    result = check_return_risk(
        sample_order
    )

    print("\nSample prediction:")
    print(
        f"Return probability: "
        f"{result['return_probability']:.4f}"
    )

    print(
        f"Risk bucket: "
        f"{result['risk_bucket']}"
    )

    print("\nTool verification successful.")