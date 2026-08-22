import json
from pathlib import Path

import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from random_forest import build_pipeline, build_search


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


# Feature Names

def get_feature_names(fitted_pipeline):
    """
    Extract feature names after preprocessing.

    Numeric features retain their original names.
    Categorical features become one-hot encoded names.
    """

    preprocessor = (fitted_pipeline.named_steps["preprocessor"])

    feature_names = (preprocessor.get_feature_names_out())

    cleaned_names = []

    for name in feature_names:

        if "__" in name:
            name = name.split("__", 1)[1]

        cleaned_names.append(name)

    return cleaned_names

# Impurity-Based Feature Importance

def analyze_feature_importance(fitted_model):
    """
    Extract impurity-based Random Forest
    feature importance.
    """

    classifier = (fitted_model.named_steps["classifier"])

    feature_names = (get_feature_names(fitted_model))

    importances = (classifier.feature_importances_)

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance_df.insert(0, "rank", importance_df.index + 1)

    return importance_df


# Semantic Feature Mapping

def add_semantic_feature(importance_df):
    """
    Map one-hot encoded features back to
    their original semantic feature.

    Example:
        payment_method_COD
            ->
        payment_method
    """

    def map_feature(feature):

        if feature.startswith("payment_method_"):
            return "payment_method"

        if feature.startswith("product_category_"):
            return "product_category"

        return feature

    importance_df = (importance_df.copy())

    importance_df["semantic_feature"] = (importance_df["feature"].apply(map_feature))

    return importance_df

# Permutation Importance

def analyze_permutation_importance(
    fitted_model,
    X_test,
    y_test,
    top_features,
):
    """
    Calculate permutation importance on the
    held-out test set for the same original
    features represented in the impurity-based
    top-5.

    This allows a direct comparison between
    impurity-based and permutation importance.
    """

    result = permutation_importance(
        fitted_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    permutation_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": (
                result.importances_mean
            ),
            "importance_std": (
                result.importances_std
            ),
        }
    )

    permutation_df = permutation_df[permutation_df["feature"].isin(top_features)]

    permutation_df = (
        permutation_df
        .sort_values(
            "importance_mean",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    permutation_df.insert(0,"rank",permutation_df.index + 1,)

    return permutation_df

# Subgroup Analysis

def calculate_subgroup_metrics(
    X_test,
    y_test,
    predictions,
    probabilities,
    group_column,
):
    """
    Calculate precision and recall for each
    subgroup in the held-out test set.
    """

    evaluation_df = (X_test.copy())

    evaluation_df["actual"] = (y_test.values)

    evaluation_df["prediction"] = (predictions)

    evaluation_df["probability"] = (probabilities)

    results = []

    for (group_value, group_df,) in evaluation_df.groupby(group_column):

        precision = precision_score(
            group_df["actual"],
            group_df["prediction"],
            zero_division=0,
        )

        recall = recall_score(
            group_df["actual"],
            group_df["prediction"],
            zero_division=0,
        )

        results.append(
            {
                "group": group_value,
                "samples": len(
                    group_df
                ),
                "actual_returns": int(
                    group_df["actual"]
                    .sum()
                ),
                "predicted_returns": int(
                    group_df["prediction"]
                    .sum()
                ),
                "precision": float(
                    precision
                ),
                "recall": float(
                    recall
                ),
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            "recall",
            ascending=True,
        )
        .reset_index(drop=True)
    )


# Main

def main():

    print("-" * 50)
    print(
        "PART 1 — RANDOM FOREST FEATURE ANALYSIS"
    )
    print("-" * 50)
     
    # Load data

    X, y = load_data()

    X_train, X_test, y_train, y_test = (split_data(X, y))

    # Reproduce required RF search

    pipeline = build_pipeline()

    search = build_search(pipeline)

    print(
        "\nTraining Random Forest with "
        "the required GridSearchCV configuration..."
    )

    search.fit(X_train, y_train)

    best_model = (search.best_estimator_)

    print(
        f"\nBest CV ROC-AUC: "
        f"{search.best_score_:.4f}"
    )

    # Held-out test evaluation
     

    probabilities = (
        best_model
        .predict_proba(X_test)[:, 1]
    )

    predictions = (
        best_model.predict(X_test)
    )

    test_roc_auc = (
        roc_auc_score(
            y_test,
            probabilities,
        )
    )

    print(
        f"Test ROC-AUC: "
        f"{test_roc_auc:.4f}"
    )

    # IMPURITY-BASED FEATURE IMPORTANCE
     
    importance_df = (
        analyze_feature_importance(
            best_model
        )
    )

    importance_df = (
        add_semantic_feature(
            importance_df
        )
    )

    importance_path = (OUTPUT_DIR / "random_forest_feature_importance.csv")

    importance_df.to_csv(importance_path, index=False)

    top_5 = (importance_df.head(5))

    print("\nTOP 5 IMPURITY-BASED FEATURES")
    print("-" * 50)

    print(
        top_5[
            [
                "rank",
                "feature",
                "semantic_feature",
                "importance",
            ]
        ].to_string(
            index=False
        )
    )
 
    # PERMUTATION IMPORTANCE

    top_semantic_features = set(
        top_5[
            "semantic_feature"
        ]
    )

    permutation_df = (
        analyze_permutation_importance(
            best_model,
            X_test,
            y_test,
            top_semantic_features,
        )
    )

    permutation_path = (OUTPUT_DIR / "random_forest_permutation_importance.csv")

    permutation_df.to_csv(permutation_path, index=False)

    print("PERMUTATION IMPORTANCE - SAME ORIGINAL TOP-5")
    print("-" * 50)

    print(permutation_df.to_string(index=False))
   
    # FEATURE REQUIREMENT CHECK

    top_features = set(top_5["semantic_feature"])

    payment_method_present = ("payment_method" in top_features)

    required_numeric_features = {
        "price_inr",
        "customer_tenure_days",
        "discount_pct",
        "num_previous_returns",
    }

    numeric_matches = (
        top_features
        & required_numeric_features
    )

    numeric_requirement_satisfied = (
        len(numeric_matches) >= 2
    )

    print("REQUIREMENT CHECK")
    print("-" * 50)

    print(
        f"\npayment_method in top 5: "
        f"{payment_method_present}"
    )

    print(
        "Required numeric features "
        f"in top 5: "
        f"{sorted(numeric_matches)}"
    )

    print(
        "Numeric requirement satisfied: "
        f"{numeric_requirement_satisfied}"
    )

    # SUBGROUP / ROOT-CAUSE ANALYSIS

    print("SUBGROUP / ROOT-CAUSE ANALYSIS")
    print("-" * 50)

    # Overall performance

    overall_precision = (
        precision_score(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    overall_recall = (
        recall_score(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    print(
        f"\nOverall test precision: "
        f"{overall_precision:.4f}"
    )

    print(
        f"Overall test recall: "
        f"{overall_recall:.4f}"
    )
     
    # Product category
    
    category_metrics = (
        calculate_subgroup_metrics(
            X_test=X_test,
            y_test=y_test,
            predictions=predictions,
            probabilities=probabilities,
            group_column="product_category",
        )
    )

    category_path = (OUTPUT_DIR / "subgroup_product_category.csv")

    category_metrics.to_csv(category_path, index=False)

    print("\nPERFORMANCE BY PRODUCT CATEGORY")
    print("-" * 50)

    print(
        category_metrics.to_string(
            index=False,
            formatters={
                "precision":
                    "{:.4f}".format,
                "recall":
                    "{:.4f}".format,
            },
        )
    )

     
    # Payment method
     

    payment_metrics = (
        calculate_subgroup_metrics(
            X_test=X_test,
            y_test=y_test,
            predictions=predictions,
            probabilities=probabilities,
            group_column="payment_method",
        )
    )

    payment_path = (
        OUTPUT_DIR
        / "subgroup_payment_method.csv"
    )

    payment_metrics.to_csv(
        payment_path,
        index=False,
    )

    print("\n" + "-" * 70)
    print(
        "PERFORMANCE BY PAYMENT METHOD"
    )
    print("-" * 70)

    print(
        payment_metrics.to_string(
            index=False,
            formatters={
                "precision":
                    "{:.4f}".format,
                "recall":
                    "{:.4f}".format,
            },
        )
    )

     
    # Identify weaker subgroups
     

    weakest_category = (
        category_metrics.iloc[0]
    )

    weakest_payment = (
        payment_metrics.iloc[0]
    )

    category_recall_gap = (
        overall_recall
        - weakest_category[
            "recall"
        ]
    )

    payment_recall_gap = (
        overall_recall
        - weakest_payment[
            "recall"
        ]
    )

    print("WEAKER SUBGROUPS")
    print("-" * 50)

    print(
        f"\nWeakest product-category recall: "
        f"{weakest_category['group']} "
        f"({weakest_category['recall']:.4f})"
    )

    print(
        f"Gap vs overall recall: "
        f"{category_recall_gap:.4f}"
    )

    print(
        f"\nWeakest payment-method recall: "
        f"{weakest_payment['group']} "
        f"({weakest_payment['recall']:.4f})"
    )

    print(
        f"Gap vs overall recall: "
        f"{payment_recall_gap:.4f}"
    )

     
    # Save subgroup summary
     

    subgroup_summary = {
        "overall": {
            "precision":
                float(
                    overall_precision
                ),
            "recall":
                float(
                    overall_recall
                ),
        },
        "product_category":
            category_metrics.to_dict(
                orient="records"
            ),
        "payment_method":
            payment_metrics.to_dict(
                orient="records"
            ),
        "weakest_product_category": {
            "group":
                str(
                    weakest_category[
                        "group"
                    ]
                ),
            "recall":
                float(
                    weakest_category[
                        "recall"
                    ]
                ),
            "precision":
                float(
                    weakest_category[
                        "precision"
                    ]
                ),
            "recall_gap_vs_overall":
                float(
                    category_recall_gap
                ),
        },
        "weakest_payment_method": {
            "group":
                str(
                    weakest_payment[
                        "group"
                    ]
                ),
            "recall":
                float(
                    weakest_payment[
                        "recall"
                    ]
                ),
            "precision":
                float(
                    weakest_payment[
                        "precision"
                    ]
                ),
            "recall_gap_vs_overall":
                float(
                    payment_recall_gap
                ),
        },
    }

    subgroup_summary_path = (OUTPUT_DIR / "subgroup_analysis.json")

    with subgroup_summary_path.open("w", encoding="utf-8") as file:
        json.dump(subgroup_summary, file, indent=4)


    # Complete analysis summary
    
    analysis_summary = {
        "best_cv_roc_auc":
            float(
                search.best_score_
            ),
        "test_roc_auc":
            float(
                test_roc_auc
            ),
        "cv_test_roc_auc_gap":
            float(
                abs(
                    search.best_score_
                    - test_roc_auc
                )
            ),
        "best_params":
            search.best_params_,
        "top_5_features":
            top_5[
                [
                    "feature",
                    "semantic_feature",
                    "importance",
                ]
            ].to_dict(
                orient="records"
            ),
        "payment_method_in_top_5":
            bool(
                payment_method_present
            ),
        "required_numeric_features_in_top_5":
            sorted(
                numeric_matches
            ),
        "numeric_requirement_satisfied":
            bool(
                numeric_requirement_satisfied
            ),
    }

    analysis_summary_path = (OUTPUT_DIR / "random_forest_analysis.json")

    with analysis_summary_path.open("w", encoding="utf-8") as file:
        json.dump(analysis_summary, file, indent=4)

     
    # Final output paths   

    print("\nANALYSIS ARTIFACTS")
    print("-" * 70)

    print(
        f"\nSaved feature importance to:"
        f"\n{importance_path}"
    )

    print(
        f"\nSaved permutation importance to:"
        f"\n{permutation_path}"
    )

    print(
        f"\nSaved product-category analysis to:"
        f"\n{category_path}"
    )

    print(
        f"\nSaved payment-method analysis to:"
        f"\n{payment_path}"
    )

    print(
        f"\nSaved subgroup summary to:"
        f"\n{subgroup_summary_path}"
    )

    print(
        f"\nSaved analysis summary to:"
        f"\n{analysis_summary_path}"
    )


if __name__ == "__main__":
    main()