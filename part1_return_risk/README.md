# Part 1 — Return-Risk Scoring Pipeline

## Objective

Flipkart's category-management team needs to identify orders that are
statistically likely to be returned before a return occurs. This Part builds a
complete, reproducible binary-classification pipeline that produces the
return-risk prediction consumed later by Part 3's `check_return_risk` tool.

The process covers deterministic data generation, verification, leakage-safe
preprocessing, a baseline, Logistic Regression, tuned Random Forest model
selection, interpretation, subgroup analysis, operating-threshold selection,
and final model serialization.

## Workflow at a Glance

```text
Seeded dataset generation → verification → stratified split
→ preprocessing pipeline → baseline and Logistic Regression
→ Random Forest tuning → interpretation and subgroup analysis
→ operating-threshold optimization → serialization and reload verification
```

---

## Task 1 — Exact Seeded Dataset

### Dataset generation and verification

The assignment's deterministic generator was used unchanged with
`np.random.default_rng(42)`. The resulting dataset is saved at
`data/orders_dataset.csv`.

> **Answer:** The generated dataset contains **6,000 rows**, **13 columns**,
> a **22.75% return rate**, and **13.05% missingness** in `rating_given`.

| Property | Result |
| --- | ---: |
| Rows | 6,000 |
| Columns | 13 |
| Not returned | 4,635 (77.25%) |
| Returned | 1,365 (22.75%) |
| Missing `rating_given` | 783 (13.05%) |

### Return rate by product category

| Product category | Orders | Returned | Return rate |
| --- | ---: | ---: | ---: |
| Apparel | 1,979 | 523 | 26.43% |
| Beauty | 579 | 116 | 20.03% |
| Electronics | 1,316 | 246 | 18.69% |
| Footwear | 1,071 | 278 | 25.96% |
| Home | 1,055 | 202 | 19.15% |

### Return rate by payment method

| Payment method | Orders | Returned | Return rate |
| --- | ---: | ---: | ---: |
| COD | 2,501 | 769 | 30.75% |
| Prepaid Card | 1,457 | 245 | 16.82% |
| Prepaid UPI | 1,448 | 245 | 16.92% |
| Wallet | 594 | 106 | 17.85% |

### Missingness mechanism

> **Answer:** `rating_given` is **MAR (Missing At Random), conditional on the
> observed `payment_method` column**.

The generator defines missingness using the observed payment method: COD
orders have a 0.22 probability of a missing rating, compared with 0.06 for
other payment methods. The observed results support this mechanism.

| Group | Missing `rating_given` |
| --- | ---: |
| COD | 22.83% |
| Non-COD | 6.06% |
| Difference | 16.77 percentage points |

This is not MCAR because missingness is associated with an observed variable.
It is not MNAR under the assignment's definition because the mechanism does
not depend on the unobserved value of `rating_given` itself.

---

## Task 2 — Leakage-Safe Preprocessing

The data is split with an 80/20 stratified train/test split using
`random_state=42`. `order_id` is excluded because it is an identifier rather
than a meaningful predictive feature.

| Feature type | Pipeline steps |
| --- | --- |
| Numeric | Median imputation → `StandardScaler` |
| Categorical | Most-frequent imputation → one-hot encoding |

> **Answer:** Preprocessing is implemented with scikit-learn
> `ColumnTransformer` and `Pipeline`, and is fitted **only on the training
> split**. The fitted transformer then transforms training and test data.
> This prevents test-set leakage.

The same preprocessing structure is used for both Logistic Regression and
Random Forest, so differences in their results are not caused by different
data-preparation rules.

---

## Task 3 — Baseline

A majority-class baseline was trained using:

```python
DummyClassifier(strategy="most_frequent")
```

| Held-out metric | Result |
| --- | ---: |
| Accuracy | 0.7725 |
| Precision | 0.0000 |
| Recall | 0.0000 |
| F1-score (`returned=1`) | 0.0000 |

> **Answer:** The baseline demonstrates the **high-accuracy, zero-recall
> trap**. It attains 77.25% accuracy merely by predicting every order as
> "not returned," but identifies none of the actual returns.

Accuracy alone is therefore unsuitable for judging success. Precision,
recall, F1-score, and ROC-AUC are used to evaluate the models against the
actual business goal: identifying potential returns early.

---

## Task 4 — Logistic Regression and Threshold Optimization

The first learned model uses a class-balanced Logistic Regression within the
same preprocessing pipeline:

```python
LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
```

Class weighting gives extra training importance to the minority returned
class.

### Default threshold results

At the default probability threshold of 0.50:

| Metric | Score |
| --- | ---: |
| Accuracy | 0.5917 |
| Precision | 0.2964 |
| Recall | 0.5788 |
| F1-score | 0.3921 |
| ROC-AUC | 0.6253 |

### F1-maximizing operating threshold

Probabilities were swept from 0.10 to 0.90 in 0.02 increments. An order is
classified as returned whenever `P(returned=1) >= threshold`; the selected
threshold maximizes F1 for `returned=1`.

> **Answer:** The Logistic Regression F1-maximizing operating threshold is
> **0.44**.

| Metric | Default (0.50) | F1-maximizing (0.44) |
| --- | ---: | ---: |
| Accuracy | 0.5917 | 0.5017 |
| Precision | 0.2964 | 0.2801 |
| Recall | 0.5788 | 0.7582 |
| F1-score | 0.3921 | 0.4091 |

> **Answer:** Lowering the threshold improves recall by **17.94 percentage
> points** and reduces precision by **1.63 percentage points**. This favors
> proactive detection of more actual returns while accepting more false
> positive return-risk flags.

This threshold belongs only to the Logistic Regression experiment. It is not
reused for the final Random Forest because models can have different
probability distributions.

---

## Task 5 — Tuned Random Forest

The winning estimator selected by GridSearchCV was the Random Forest in the same preprocessing pipeline:

```python
RandomForestClassifier(class_weight="balanced", random_state=42)
```

`GridSearchCV` performs 5-fold `StratifiedKFold` cross-validation using
ROC-AUC scoring.

| Search setting | Value |
| --- | --- |
| `n_estimators` | 100, 200 |
| `max_depth` | 6, 10, `None` |
| Configurations | 6 |
| Total CV fits | 30 |
| Selection metric | ROC-AUC |

ROC-AUC is appropriate because the target is imbalanced and it measures the
quality of probability ranking across thresholds rather than relying on one
classification cutoff.

> **Answer:** The best configuration is **`max_depth=6`** and
> **`n_estimators=100`**.

| Measure | Result |
| --- | ---: |
| Best CV ROC-AUC | 0.6178 |
| Test ROC-AUC | 0.6143 |
| CV/test ROC-AUC gap | 0.0035 |
| Accuracy | 0.6408 |
| Precision | 0.3188 |
| Recall | 0.5092 |
| F1-score | 0.3921 |

> **Answer:** The CV/test ROC-AUC gap is **0.0035**, well below the 0.05
> tolerance, providing evidence against severe overfitting.

---

## Task 6 — Model Explanation

### Impurity-based importance

Feature importance was extracted from the fitted Random Forest using
`.feature_importances_`. One-hot feature names are mapped back to their
original semantic feature where needed.

| Rank | Transformed feature | Semantic feature | Importance |
| ---: | --- | --- | ---: |
| 1 | `payment_method_COD` | `payment_method` | 0.166461 |
| 2 | `price_inr` | `price_inr` | 0.137116 |
| 3 | `customer_tenure_days` | `customer_tenure_days` | 0.107431 |
| 4 | `delivery_distance_km` | `delivery_distance_km` | 0.097244 |
| 5 | `discount_pct` | `discount_pct` | 0.089011 |

> **Answer:** The required top-five coverage is satisfied: `payment_method`
> is present, as are `price_inr`, `customer_tenure_days`, and `discount_pct`.

### Interpretation of the Top Five Features

#### 1. `payment_method`

`payment_method` is the strongest feature according to impurity-based
importance. This is plausible because different payment methods are associated
with substantially different observed return rates in the generated dataset.
COD has a return rate of 30.75%, compared with 16.82% for Prepaid Card,
16.92% for Prepaid UPI, and 17.85% for Wallet. Payment method therefore
provides the model with a strong signal for distinguishing orders with
different return-risk profiles. This is an observed predictive association
in the generated data, not evidence that payment method itself causes
returns.

#### 2. `price_inr`

`price_inr` is the second most important feature according to impurity-based
importance. Order value can plausibly influence return behavior because
higher- and lower-value purchases may involve different customer
expectations, purchasing decisions, and willingness to initiate a return.
The model therefore uses order price as a useful signal when estimating
return risk. This should be interpreted as a predictive relationship rather
than a causal conclusion.

#### 3. `customer_tenure_days`

`customer_tenure_days` is the third most important feature. Customer tenure
provides information about how long the customer has been associated with
the platform, which can plausibly distinguish newer customers from more
established customers with different purchasing and return patterns. The
feature therefore provides customer-history information that the Random
Forest can use when estimating return risk.

#### 4. `delivery_distance_km`

`delivery_distance_km` appears fourth in impurity-based importance. Delivery
distance is plausibly related to the operational characteristics of an
order and may capture differences in the delivery experience associated
with longer or shorter deliveries. However, its permutation importance is
negative on the held-out test set, indicating that its relatively high
impurity-based importance does not translate into useful independent
predictive contribution in this experiment. It should therefore be
interpreted cautiously.

#### 5. `discount_pct`

`discount_pct` is the fifth most important feature according to
impurity-based importance. Discount level can plausibly capture differences
in purchasing motivation and customer expectations, since discounted
products may involve different purchase decisions from full-price orders.
The Random Forest identifies discount percentage as a potentially useful
internal splitting feature, but its negative permutation importance suggests
that its independent predictive contribution on the held-out test set is
weak. Therefore, its impurity-based importance should also be interpreted
cautiously.

These interpretations describe plausible predictive relationships in the
generated dataset. Feature importance does not establish that any of these
variables causally produces a return.

### Permutation importance

Permutation importance was calculated on the held-out test set with ROC-AUC
scoring for the same original features represented in the top five.

| Feature | Impurity importance | Permutation importance |
| --- | ---: | ---: |
| `payment_method` | 0.166461 | 0.097461 |
| `price_inr` | 0.137116 | 0.008015 |
| `customer_tenure_days` | 0.107431 | -0.005192 |
| `delivery_distance_km` | 0.097244 | -0.002711 |
| `discount_pct` | 0.089011 | -0.002868 |

> **Answer:** `delivery_distance_km` is a clear disagreement case: it ranks
> fourth by impurity importance but has negative permutation importance on
> held-out data. `customer_tenure_days` and `discount_pct` also lose most of
> their apparent importance under permutation.

Impurity-based importance can overrate a noisy continuous feature because it
offers many candidate split points, whereas permutation importance directly
measures the loss in held-out performance after disrupting that feature.

---

## Task 7 — Subgroup / Root-Cause Analysis

The winning Random Forest was evaluated separately by `product_category` and
`payment_method`. Overall held-out precision is 0.3188 and recall is 0.5092.

### Product category

| Category | Samples | Actual returns | Predicted returns | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Electronics | 261 | 52 | 61 | 0.2787 | 0.3269 |
| Footwear | 217 | 56 | 84 | 0.3333 | 0.5000 |
| Apparel | 385 | 100 | 155 | 0.3419 | 0.5300 |
| Beauty | 116 | 31 | 38 | 0.5000 | 0.6129 |
| Home | 221 | 34 | 98 | 0.2245 | 0.6471 |

> **Answer:** **Electronics** is the weakest product-category subgroup. Its
> recall is **0.3269**, which is **18.22 percentage points** below overall
> recall.

**Specific proposed intervention:** evaluate an Electronics-specific decision
threshold using a validation split. This may improve Electronics recall
without changing the global model, while avoiding tuning against the final
test set.

### Payment method

| Payment method | Samples | Actual returns | Predicted returns | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prepaid Card | 283 | 49 | 2 | 0.0000 | 0.0000 |
| Prepaid UPI | 294 | 48 | 3 | 0.6667 | 0.0417 |
| Wallet | 120 | 21 | 2 | 0.5000 | 0.0476 |
| COD | 503 | 155 | 429 | 0.3170 | 0.8774 |

> **Answer:** **Prepaid Card** is the weakest payment-method subgroup, with
> **0.0000 recall** — a **50.92 percentage-point** gap from overall recall.

**Specific proposed intervention:** evaluate payment-method-specific
calibration or decision thresholds using a validation set, particularly for
prepaid-card orders. It must be validated experimentally rather than tuned on
the final test set.

---

## Task 8 — Final Artifact and Random Forest Operating Threshold

The tuned Random Forest from Task 5, including the fitted preprocessing
pipeline, is the final selected model.

> **Answer:** The final artifact is saved at
> **`models/return_risk_model.pkl`**.

### Final-model operating threshold

The winning Random Forest pipeline's `predict_proba(X_test)[:, 1]` output was swept from
0.10 to 0.90 in 0.02 increments. The threshold that maximizes F1 for the
positive class was selected.

> **Answer:** The Random Forest F1-maximizing **operating threshold** is
> **t*_rf = 0.46**.

| Metric | Default (0.50) | F1-maximizing (0.46) |
| --- | ---: | ---: |
| Accuracy | 0.6408 | 0.5783 |
| Precision | 0.3188 | 0.2938 |
| Recall | 0.5092 | 0.6081 |
| F1-score | 0.3921 | 0.3962 |

> **Answer:** Moving from 0.50 to 0.46 raises recall by **9.89 percentage
> points** and reduces precision by **2.50 percentage points**. Part 3 will
> use this Random Forest-specific operating threshold when assigning risk
> buckets.

The Logistic Regression threshold of 0.44 is deliberately not reused: it was
derived from a different model and probability scale.

### Serialization verification

The serialized pipeline was reloaded successfully and verified with both:

```python
predict()
predict_proba()
```

> **Answer:** The reload check confirms that the artifact is the complete
> fitted preprocessing + tuned Random Forest pipeline that Part 3 is expected
> to load and call.

---

## Outputs and Artifacts

| Artifact | Purpose |
| --- | --- |
| `outputs/random_forest_metrics.json` | Final Random Forest test metrics |
| `outputs/random_forest_cv_results.csv` | Grid-search cross-validation results |
| `outputs/random_forest_feature_importance.csv` | Impurity-based importance |
| `outputs/random_forest_permutation_importance.csv` | Held-out permutation importance |
| `outputs/subgroup_product_category.csv` | Category subgroup results |
| `outputs/subgroup_payment_method.csv` | Payment-method subgroup results |
| `outputs/random_forest_threshold_metrics.csv` | Complete RF threshold sweep |
| `outputs/random_forest_threshold.json` | Selected RF operating threshold |
| `models/return_risk_model.pkl` | Serialized final pipeline |

## Engineering Decisions

- **Why use a DummyClassifier?** It establishes the majority-class reference
  and exposes why accuracy alone is misleading for this imbalanced target.
- **Why class weighting?** Returned orders are 22.75% of the data, so
  `class_weight="balanced"` gives the minority class appropriate training
  emphasis.
- **Why ROC-AUC for Random Forest selection?** It evaluates ranking quality
  across thresholds and is more informative than accuracy alone here.
- **Why reuse preprocessing?** It keeps model comparison controlled and
  eliminates data preparation as an uncontrolled difference.
- **Why use two importance methods?** Split-based importance explains model
  internals; permutation importance tests held-out predictive contribution.
- **Why analyze subgroups?** Aggregate metrics can hide operational failures
  in particular product or payment groups.

## Part 1 Requirement Coverage

| Requirement | Status |
| --- | --- |
| Exact 6,000-row, 13-column seeded data | ✅ |
| MAR missingness and COD/non-COD gap reported | ✅ |
| Leakage-safe preprocessing and Dummy baseline | ✅ |
| Logistic Regression threshold trade-off reported | ✅ |
| Tuned Random Forest with CV/test gap analysis | ✅ |
| Importance comparison and continuous-feature bias explained | ✅ |
| Product and payment subgroup analysis with targeted interventions | ✅ |
| Saved tuned RF pipeline, reload check, and RF threshold | ✅ |

## Conclusion

> **Part 1 is complete.** It produces a reproducible, serialized
> return-risk pipeline with a held-out ROC-AUC of **0.6143**, a small
> CV/test gap of **0.0035**, and an F1-maximizing Random Forest operating
> threshold of **0.46**. The artifact is ready for integration into Part 3.