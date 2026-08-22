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

---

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

# Milestone 1 Status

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
* [x] Leakage-safe preprocessing pipeline
* [x] DummyClassifier baseline
* [x] Logistic Regression
* [x] Decision-threshold analysis
* [ ] Random Forest + GridSearchCV
* [ ] Feature importance analysis
* [ ] Permutation importance
* [ ] Subgroup performance analysis
* [ ] Final Random Forest artifact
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

# Milestone 2 — Leakage-Safe Preprocessing & Baseline

## Objective

Establish a reproducible and leakage-safe machine-learning evaluation pipeline before introducing more complex models.

## Train/Test Strategy

The dataset is divided using a stratified 80/20 train/test split with `random_state=42`.

The resulting split contains:

* 4,800 training samples
* 1,200 test samples

The return rate remains 22.75% in both splits, confirming that stratification preserved the target distribution.

## Feature Handling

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

## Baseline Model

A `DummyClassifier` using the `most_frequent` strategy was established as the baseline.

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 77.25% |
| Precision |  0.00% |
| Recall    |  0.00% |
| F1-score  |  0.00% |

## Interpretation

The baseline predicts every order as **not returned**.

This produces 77.25% accuracy because 77.25% of the dataset belongs to the negative class. However, the model identifies none of the actual returns, producing zero recall and zero F1-score for the positive class.

This establishes why accuracy alone is not an appropriate measure of success for the return-risk problem. Subsequent models must demonstrate meaningful improvement in identifying the `returned=1` class.

## Engineering Decision

The baseline is intentionally implemented before the more sophisticated models.

This provides a reference point for determining whether Logistic Regression and Random Forest are actually learning useful patterns rather than simply producing an apparently high accuracy score due to the class distribution.

## Next Step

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