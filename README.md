# Flipkart Order Intelligence & Support Assistant

An end-to-end machine learning and agentic AI system for Flipkart-style order support workflows.

The project combines three connected capabilities:

1. **Return-risk prediction** — estimate whether an order is likely to be returned.
2. **Product-image classification** — identify the category of a product image using transfer learning.
3. **Support agent** — a LangGraph-based assistant that combines both trained models with a retrieval-augmented policy knowledge base.

The three parts are intentionally connected. Parts 1 and 2 produce trained model artifacts that are consumed as real callable tools by Part 3.

---

# Project Architecture

```text
                         ┌──────────────────────┐
                         │      SUPPORT USER    │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │    LangGraph Agent   │
                         └──────────┬───────────┘
                                    │
                  ┌─────────────────┼─────────────────┐
                  │                 │                 │
                  ▼                 ▼                 ▼
            Policy Question   Return-Risk       Product Image
                  │             Question           Question
                  ▼                 ▼                 ▼
              Policy RAG      Part 1 Model       Part 2 Model
                  │                 │                 │
                  └─────────────────┼─────────────────┘
                                    ▼
                              Final Response
```

# Part 1 — Return-Risk Scoring Pipeline

## Objective

The objective of Part 1 is to build a machine-learning pipeline capable of estimating whether an e-commerce order is likely to be returned before the return occurs.

The pipeline will cover:

* deterministic dataset generation
* dataset verification and exploratory analysis
* leakage-safe preprocessing
* baseline classification
* Logistic Regression
* decision-threshold optimization
* Random Forest model selection
* model interpretation
* permutation importance
* subgroup analysis
* final model serialization

The final trained Random Forest pipeline will later be consumed by Part 3 as the `check_return_risk` tool.

---

## Milestone 1 — Deterministic Dataset Generation & Verification

### Objective

Generate the exact seeded dataset specified by the project brief and verify that its structure and statistical properties match the expected data-generating process.

### Why a deterministic dataset?

The project brief provides a fixed dataset-generation procedure using a seeded random number generator.

The generator is intentionally kept unchanged so that:

* the dataset is reproducible;
* downstream experiments operate on the required data;
* model results can be independently regenerated;
* the final model artifact used by Part 3 is based on the same dataset specification.

The generator uses `np.random.default_rng(42)` and produces exactly 6,000 synthetic e-commerce orders.

---

## Dataset Generation

### Implementation

The generator is located at:

```text
part1_return_risk/generate_orders.py
```

It generates the following information for each order:

* order ID
* product category
* product price
* discount percentage
* payment method
* customer tenure
* number of previous orders
* number of previous returns
* delivery distance
* delivery time
* weekend-order indicator
* customer rating
* return outcome

The resulting dataset is saved to:

```text
data/orders_dataset.csv
```

### Result

```text
Rows:        6,000
Columns:     13
Return rate: 22.75%
```

The generated dataset satisfies the required dimensionality and falls within the expected return-rate range specified by the project brief.

---

# Dataset Verification

The verification logic is implemented in:

```text
part1_return_risk/verify_dataset.py
```

The script checks:

* dataset dimensions
* column names
* data types
* missing values
* target distribution
* return rate by product category
* return rate by payment method
* rating missingness by payment method

---

## Dataset Structure

The generated dataset contains exactly:

```text
6,000 rows
13 columns
```

The target variable is:

```text
returned
```

with:

```text
0 = Not Returned
1 = Returned
```

### Target distribution

| Outcome      | Orders | Percentage |
| ------------ | -----: | ---------: |
| Not Returned |  4,635 |     77.25% |
| Returned     |  1,365 |     22.75% |

The target is therefore imbalanced, although not extremely rare.

This makes a naive accuracy-only evaluation potentially misleading. Later modeling stages will therefore compare against a baseline and use class-sensitive metrics such as F1, precision, recall, and ROC-AUC.

---

# Initial Exploratory Findings

## Return Rate by Product Category

| Product Category | Orders | Returned | Return Rate |
| ---------------- | -----: | -------: | ----------: |
| Apparel          |  1,979 |      523 |      26.43% |
| Beauty           |    579 |      116 |      20.03% |
| Electronics      |  1,316 |      246 |      18.69% |
| Footwear         |  1,071 |      278 |      25.96% |
| Home             |  1,055 |      202 |      19.15% |

The initial data shows higher observed return rates for **Apparel** and **Footwear**, while **Electronics** has the lowest observed return rate.

These are descriptive statistics only at this stage; they do not establish causality.

---

## Return Rate by Payment Method

| Payment Method | Orders | Returned | Return Rate |
| -------------- | -----: | -------: | ----------: |
| COD            |  2,501 |      769 |      30.75% |
| Prepaid Card   |  1,457 |      245 |      16.82% |
| Prepaid UPI    |  1,448 |      245 |      16.92% |
| Wallet         |    594 |      106 |      17.85% |

A substantial difference is visible between COD and prepaid orders.

COD orders have an observed return rate of **30.75%**, compared with approximately **17%** for the prepaid payment methods.

This is particularly relevant because `payment_method` is also involved in the missingness mechanism of `rating_given`.

---

# Missing Data Analysis

The only column containing missing values is:

```text
rating_given
```

There are:

```text
783 missing values
13.05% missingness
```

### Missingness by payment method

| Payment Method      | Missing Rating |
| ------------------- | -------------: |
| COD                 |         22.83% |
| Prepaid Card        |          6.31% |
| Prepaid UPI         |          5.66% |
| Wallet              |          6.40% |
| **Non-COD overall** |      **6.06%** |

The measured difference between COD and non-COD orders is:

```text
22.83% − 6.06% = 16.77 percentage points
```

---

## Missingness Classification: MAR

The missingness mechanism is classified as:

> **MAR — Missing At Random**

The reason is based directly on how the dataset was generated.

The probability that `rating_given` is missing depends on the observed `payment_method` variable:

* COD orders have approximately a 22% missingness probability.
* Non-COD orders have approximately a 6% missingness probability.

The observed data confirms this dependency:

```text
COD:      22.83%
Non-COD:   6.06%
Gap:      16.77 percentage points
```

Therefore the missingness is not consistent with **MCAR**, because the probability of missingness is demonstrably related to another observed variable.

It is also not classified as **MNAR** under the project's definition because the missingness mechanism is not based on the unobserved value of `rating_given` itself.

This finding will inform the preprocessing strategy in the next milestone.

---

### Milestone 1 — Dataset Generation & Verification

* [x] Project environment initialized
* [x] Repository initialized
* [x] Project structure created
* [x] Dependencies installed
* [x] Deterministic dataset generator created
* [x] Dataset generated
* [x] Dataset dimensions verified
* [x] Target distribution verified
* [x] Missingness analyzed
* [x] Return rate by product category analyzed
* [x] Return rate by payment method analyzed
* [x] MAR mechanism identified

### Milestone 2 — Leakage-Safe Preprocessing & Baseline

* [x] Leakage-safe preprocessing pipeline
* [x] Stratified train/test split
* [x] DummyClassifier baseline
* [x] Baseline metrics recorded

### Milestone 3 — Logistic Regression & Threshold Optimization

* [x] Class-balanced Logistic Regression
* [x] Default-threshold evaluation
* [x] Threshold sweep
* [x] F1-maximizing threshold identified
* [x] Precision/recall trade-off analyzed

### Milestone 4 — Random Forest & Model Interpretation

* [x] Random Forest + GridSearchCV
* [x] 5-fold StratifiedKFold
* [x] ROC-AUC model selection
* [x] Held-out test evaluation
* [x] CV/test ROC-AUC gap analysis
* [x] Impurity-based feature importance
* [x] Permutation importance
* [x] Feature-importance comparison
* [x] Product-category subgroup analysis
* [x] Payment-method subgroup analysis
* [x] Weaker subgroup identification
* [x] RF Threshold
* [ ] Final Random Forest artifact

### Future Milestones

* [ ] Part 2 image classifier
* [ ] Part 3 support agent

---

# Engineering Log

## Milestone 1 — Dataset Generation & Verification

### What was done

Created a deterministic synthetic order dataset using the exact generation procedure specified by the project brief.

Added a verification script to independently inspect the generated dataset and its target/missingness distributions.

### Key design decisions

**1. Keep the data-generating process unchanged**

The generator was not modified because the project specifies an exact seeded process and downstream acceptance criteria depend on its resulting distribution.

**2. Separate generation from verification**

Dataset generation and dataset analysis are kept in separate scripts:

```text
generate_orders.py
        ↓
orders_dataset.csv
        ↓
verify_dataset.py
```

This makes generation reproducible and verification independently executable.

**3. Keep generated data under `data/`**

The generated dataset is stored under:

```text
data/orders_dataset.csv
```

rather than alongside the implementation code. This separates source code from generated artifacts.

**4. Analyze missingness before preprocessing**

The missingness mechanism of `rating_given` is investigated before deciding how to handle it. This prevents preprocessing choices from being made without understanding the underlying data-generating process.

### Next milestone

The next step is to construct a **leakage-safe preprocessing pipeline** using `ColumnTransformer` and `Pipeline`, followed by the required `DummyClassifier` baseline.

The train/test split will be performed before fitting preprocessing transformations so that information from the held-out test set cannot influence the training pipeline.

---

## Milestone 2 — Leakage-Safe Preprocessing & Baseline

### Objective

Establish a reproducible and leakage-safe machine-learning evaluation pipeline before introducing more complex models.

### Train/Test Strategy

The dataset is divided using a stratified 80/20 train/test split with `random_state=42`.

The resulting split contains:

* 4,800 training samples
* 1,200 test samples

The return rate remains 22.75% in both splits, confirming that stratification preserved the target distribution.

### Feature Handling

The `order_id` column is excluded because it is an identifier rather than a meaningful predictive feature.

Features are divided into numerical and categorical groups.

Numerical features use:

```text
Median Imputation → Standard Scaling
```

Categorical features use:

```text
Most-Frequent Imputation → One-Hot Encoding
```

All preprocessing is contained inside a scikit-learn `Pipeline` and `ColumnTransformer`.

This ensures that preprocessing parameters are learned from the training data rather than from the complete dataset, preventing test-set leakage.

### Baseline Model

A `DummyClassifier` using the `most_frequent` strategy was established as the baseline.

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 77.25% |
| Precision |  0.00% |
| Recall    |  0.00% |
| F1-score  |  0.00% |

### Interpretation

The baseline predicts every order as **not returned**.

This produces 77.25% accuracy because 77.25% of the dataset belongs to the negative class. However, the model identifies none of the actual returns, producing zero recall and zero F1-score for the positive class.

This establishes why accuracy alone is not an appropriate measure of success for the return-risk problem. Subsequent models must demonstrate meaningful improvement in identifying the `returned=1` class.

### Engineering Decision

The baseline is intentionally implemented before the more sophisticated models.

This provides a reference point for determining whether Logistic Regression and Random Forest are actually learning useful patterns rather than simply producing an apparently high accuracy score due to the class distribution.

### Next Step

The next milestone is to refactor the training code into reusable components and train the required **class-balanced Logistic Regression** model.

The Logistic Regression stage will evaluate:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Decision-threshold performance from 0.1 to 0.9

## Milestone 3 — Logistic Regression & Threshold Optimization

### Objective

Train the required class-balanced Logistic Regression model and investigate
how the classification threshold affects the precision/recall trade-off.

### Logistic Regression Configuration

The model uses:

- `class_weight="balanced"`
- `random_state=42`
- `max_iter=1000`

The same leakage-safe preprocessing pipeline established in Milestone 2
is used inside the model pipeline.

### Default Threshold Results

At the standard classification threshold of 0.50:

| Metric | Score |
|---|---:|
| Accuracy | 59.17% |
| Precision | 29.64% |
| Recall | 57.88% |
| F1-score | 39.21% |
| ROC-AUC | 62.53% |

The ROC-AUC of 0.6253 indicates that the model has predictive signal
above random ranking, although there is substantial room for improvement.

### Threshold Optimization

A threshold sweep from 0.10 to 0.90 was performed.

The threshold maximizing F1-score was:

> **0.44**

Results at the selected threshold:

| Metric | Default (0.50) | Optimized (0.44) |
|---|---:|---:|
| Accuracy | 59.17% | 50.17% |
| Precision | 29.64% | 28.01% |
| Recall | 57.88% | 75.82% |
| F1-score | 39.21% | 40.91% |

### Threshold Trade-off

Reducing the threshold from 0.50 to 0.44 increases recall from
57.88% to 75.82%, an improvement of **17.94 percentage points**.

Precision decreases from 29.64% to 28.01%, a reduction of **1.63
percentage points**.

The F1-score also improves from 39.21% to 40.91%.

Therefore, 0.44 provides the best F1 balance among the evaluated
thresholds.

The result demonstrates the operational trade-off of the return-risk
classifier: lowering the threshold allows the system to identify more
potential returns, at the cost of flagging more non-returning orders.

### Experiment Artifacts

The experiment produces:

```text
part1_return_risk/outputs/
├── logistic_metrics.json
└── threshold_results.csv
```

---

## Milestone 4 — Random Forest, Feature Importance & Subgroup Analysis

### Objective

This milestone extends the return-risk pipeline beyond Logistic Regression
with a tuned Random Forest. It evaluates both overall predictive performance
and model behavior across features and operational subgroups.

The analysis covers:

* Random Forest model selection with cross-validation
* held-out test evaluation and CV/test comparison
* impurity-based and permutation feature importance
* product-category and payment-method subgroup analysis
* identification of weaker-performing subgroups

---

### Random Forest Configuration

The Random Forest uses the same leakage-safe preprocessing pipeline as
Logistic Regression, keeping model comparison controlled.

```python
RandomForestClassifier(
    class_weight="balanced",
    random_state=42
)
```

`GridSearchCV` evaluates the following parameter grid using 5-fold
`StratifiedKFold` cross-validation and ROC-AUC scoring:

| Parameter | Values |
| --- | --- |
| `n_estimators` | 100, 200 |
| `max_depth` | 6, 10, `None` |

This produces 6 configurations and 30 total model fits. ROC-AUC is used
because the target is imbalanced and ranking return-risk probabilities is more
informative than accuracy alone.

#### Best configuration and performance

| Measure | Result |
| --- | ---: |
| Best parameters | `max_depth=6`, `n_estimators=100` |
| Best CV ROC-AUC | 0.6178 |
| Test ROC-AUC | 0.6143 |
| CV/test ROC-AUC gap | 0.0035 |

The small CV/test gap provides evidence against severe overfitting.

| Held-out test metric | Score |
| --- | ---: |
| Accuracy | 0.6408 |
| Precision | 0.3188 |
| Recall | 0.5092 |
| F1-score | 0.3921 |
| ROC-AUC | 0.6143 |

---

### Feature Importance

#### Impurity-based importance

The Random Forest's built-in `feature_importances_` values identify the
following top features:

| Rank | Encoded feature | Semantic feature | Importance |
| ---: | --- | --- | ---: |
| 1 | `payment_method_COD` | `payment_method` | 0.166461 |
| 2 | `price_inr` | `price_inr` | 0.137116 |
| 3 | `customer_tenure_days` | `customer_tenure_days` | 0.107431 |
| 4 | `delivery_distance_km` | `delivery_distance_km` | 0.097244 |
| 5 | `discount_pct` | `discount_pct` | 0.089011 |

`payment_method` appears in the top five, alongside three required numerical
features: `price_inr`, `customer_tenure_days`, and `discount_pct`.

#### Permutation importance

Permutation importance was calculated on the held-out test set using ROC-AUC
for the same original features represented in the impurity-based top five.

| Rank | Feature | Permutation importance |
| ---: | --- | ---: |
| 1 | `payment_method` | 0.097461 |
| 2 | `price_inr` | 0.008015 |
| 3 | `delivery_distance_km` | -0.002711 |
| 4 | `discount_pct` | -0.002868 |
| 5 | `customer_tenure_days` | -0.005192 |

#### Interpretation

`delivery_distance_km` ranks fourth by impurity importance (0.097244), but
its permutation importance is negative (-0.002711). This illustrates why
impurity importance alone should not be treated as definitive evidence of
held-out predictive value: continuous variables can receive extra split-based
importance because they offer many possible split points.

Both measures are retained. Impurity importance describes how the forest uses
features internally, while permutation importance measures the effect of
disrupting a feature on held-out performance.

---

### Subgroup Analysis

Overall held-out precision is **0.3188** and recall is **0.5092**. The model
was also evaluated separately by product category and payment method, since
global metrics can mask operational weaknesses.

#### Product category

| Category | Samples | Actual returns | Predicted returns | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Electronics | 261 | 52 | 61 | 0.2787 | 0.3269 |
| Footwear | 217 | 56 | 84 | 0.3333 | 0.5000 |
| Apparel | 385 | 100 | 155 | 0.3419 | 0.5300 |
| Beauty | 116 | 31 | 38 | 0.5000 | 0.6129 |
| Home | 221 | 34 | 98 | 0.2245 | 0.6471 |

**Electronics** is the weakest product-category subgroup, with recall of
0.3269—18.22 percentage points below overall recall. Potential follow-up
experiments include category-specific features, improved representation of
return behavior, and category-aware decision thresholds.

#### Payment method

| Payment method | Samples | Actual returns | Predicted returns | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prepaid Card | 283 | 49 | 2 | 0.0000 | 0.0000 |
| Prepaid UPI | 294 | 48 | 3 | 0.6667 | 0.0417 |
| Wallet | 120 | 21 | 2 | 0.5000 | 0.0476 |
| COD | 503 | 155 | 429 | 0.3170 | 0.8774 |

**Prepaid Card** is the weakest payment-method subgroup, with zero recall,
compared with 0.8774 for COD. This is notable because `payment_method` is the
strongest impurity-based feature. Future experiments may assess
payment-method-specific calibration, thresholds, representation of prepaid
return examples, or additional behavioral features. These interventions must
be validated before adoption.

---

### Analysis Artifacts

The Milestone 4 analysis preserves quantitative results separately from model
implementation:

```text
part1_return_risk/outputs/
├── random_forest_analysis.json
├── random_forest_cv_results.csv
├── random_forest_feature_importance.csv
├── random_forest_metrics.json
├── random_forest_permutation_importance.csv
├── subgroup_analysis.json
├── subgroup_payment_method.csv
└── subgroup_product_category.csv
```

### Milestone 5 - Random Forest Decision Threshold

The Random Forest's default classification threshold is `0.50`. However,
the assignment requires the final Random Forest's own probability scale to be
evaluated separately from the Logistic Regression threshold.

Therefore, the Random Forest was evaluated using its own:

```python
predict_proba(X_test)[:, 1]
```
output 

A threshold sweep was performed from 0.10 to 0.90 in increments of 0.02. For
each threshold, an order is classified as returned when:

```text
P(returned = 1) >= threshold
```

The operating threshold was selected by maximizing the F1-score for the
`returned = 1` class.

| Threshold-search setting | Value |
| --- | --- |
| Threshold range | 0.10 to 0.90 |
| Step size | 0.02 |
| Selection metric | F1-score |
| Test ROC-AUC | 0.6143 |

| Metric | Default threshold (0.50) | F1-maximizing threshold (0.46) |
| --- | ---: | ---: |
| Accuracy | 0.6408 | 0.5783 |
| Precision | 0.3188 | 0.2938 |
| Recall | 0.5092 | 0.6081 |
| F1-score | 0.3921 | 0.3962 |

The selected Random Forest **operating threshold** is **0.46**. Lowering it
from 0.50 increases recall by approximately 9.89 percentage points, while
precision decreases by approximately 2.50 percentage points. This operating
point favors identifying more actual returns while accepting additional
false-positive return-risk predictions.

This threshold is specific to the Random Forest. The Logistic Regression
threshold (0.44) is not reused because each model can produce a different
probability distribution; the Random Forest's `predict_proba()` output must
therefore be calibrated independently.

The complete threshold sweep and selected operating point are saved at:

```text
part1_return_risk/outputs/random_forest_threshold_metrics.csv
part1_return_risk/outputs/random_forest_threshold.json
```

The Part 3 return-risk tool will use the 0.46 operating threshold when mapping
the Random Forest's predicted probability to risk buckets.

---

### Final Model Serialization

The validated preprocessing and Random Forest pipeline has been serialized
and verified successfully at:

```text
models/return_risk_model.pkl
```

The final Random Forest configuration is:

```text
max_depth:     6
n_estimators:  100
Best CV ROC-AUC: 0.6178
```

Before serialization, the Random Forest's own `predict_proba()` output was
used to perform the required threshold sweep. The F1-maximizing operating
threshold was:
```text
t*_rf = 0.46
```
At this threshold:

```text
Precision: 0.2938
Recall:    0.6081
F1-score:  0.3962
```

The threshold is stored separately in:

`part1_return_risk/outputs/random_forest_threshold.json`

The complete pipeline was reloaded successfully and verified with both
`predict()` and `predict_proba()`.

The model artifact is ready to be consumed by Part 3 as the
`check_return_risk` tool.

### Next

**Part 2 — Product Image Classification**
