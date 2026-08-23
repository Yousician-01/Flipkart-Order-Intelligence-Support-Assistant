# Flipkart Order Intelligence & Support Assistant

An end-to-end, local machine-learning and agentic-AI system for Flipkart-style
customer-support workflows. The project connects three components rather than
delivering three independent exercises:

1. **Return-risk scoring** — predicts whether an order is likely to be returned.
2. **Product-image classification** — categorises a product image with transfer learning.
3. **Grounded support agent** — uses local RAG and invokes the real model artifacts from Parts 1 and 2.

## Project Architecture

```text
                                  Support user
                                      │
                                      ▼
                           LangGraph support agent
                                      │
             ┌────────────────────────┼────────────────────────┐
             ▼                        ▼                        ▼
      Policy question          Return-risk question      Product-image question
             │                        │                        │
      Local FAISS RAG       Part 1 Random Forest      Part 2 ResNet-18
             │                        │                        │
             └────────────────────────┴────────────────────────┘
                                      ▼
                     Deterministic structured JSON response
```

The graded configuration is fully local: it uses `all-MiniLM-L6-v2`, FAISS,
the committed model artifacts, and deterministic `MOCK_LLM`. No API key,
external LLM, or paid service is required.

## Results at a Glance

| Component | Key result | Detailed documentation |
| --- | --- | --- |
| Part 1 — Return-risk pipeline | RF test ROC-AUC **0.6143**; F1-maximizing threshold **0.46** | [Part 1 README](part1_return_risk/README.md) |
| Part 2 — Image classifier | Best validation accuracy **89.60%**; test accuracy **88.91%** | [Part 2 README](part2_image_classifier/README.md) |
| Part 3 — Support agent | **10** final transcripts; document-level Recall@3 **0.8333** | [Part 3 README](part3_support_agent/README.md) |

---

## Part 1 — Return-Risk Scoring Pipeline

Part 1 builds the return-risk model consumed by the Part 3
`check_return_risk` tool.

### Data and preprocessing

The deterministic generator produces the committed
[`data/orders_dataset.csv`](data/orders_dataset.csv) dataset.

| Property | Result |
| --- | ---: |
| Rows / columns | 6,000 / 13 |
| Return rate | 22.75% |
| Missing `rating_given` | 13.05% |
| Train/test split | Stratified 80/20, `random_state=42` |

`rating_given` missingness is **MAR**, conditional on observed
`payment_method`: COD has 22.83% missingness versus 6.06% for non-COD orders.
The preprocessing pipeline uses training-only fitting, median numeric
imputation, mode categorical imputation, one-hot encoding, and scaling.

### Models and evaluation

| Model | Key result |
| --- | --- |
| Majority `DummyClassifier` | 77.25% accuracy but 0.0000 recall and F1 for returned orders |
| Balanced Logistic Regression | ROC-AUC 0.6253; default F1 0.3921 |
| Tuned Random Forest | CV ROC-AUC 0.6178; held-out ROC-AUC 0.6143 |

The dummy baseline illustrates the **high-accuracy, zero-recall trap**: it
predicts every order as not returned and therefore identifies no actual return.

Lowering the Logistic Regression threshold prioritizes recall of actual
returns, accepting more false positives in exchange for reducing missed
returns; recall increased from 57.88% to 75.82% while precision decreased from
29.64% to 28.01%.

The winning Random Forest was selected with five-fold `StratifiedKFold`
GridSearchCV over `n_estimators` of 100/200 and `max_depth` of 6/10/None.
Its best configuration is `n_estimators=100`, `max_depth=6`.

### Model artifact and integration

The complete fitted preprocessing + Random Forest pipeline is saved as
[`models/return_risk_model.pkl`](models/return_risk_model.pkl). Part 3 loads
this artifact and calls `predict_proba()`; it does not recreate or hardcode the
model.

Risk buckets use `t*_rf = 0.46`, the F1-maximizing threshold computed by
sweeping the saved Random Forest's own `predict_proba()` output on the held-out
test set. This threshold is independent of the Logistic Regression threshold
from Part 1 Task 5.

| Return probability | Bucket |
| --- | --- |
| `< 0.46` | Low |
| `0.46 ≤ p < 0.61` | Medium |
| `≥ 0.61` | High |

The detailed README includes threshold trade-offs, feature and permutation
importance, subgroup analysis, and serialization verification:
[Part 1 documentation](part1_return_risk/README.md).

---

## Part 2 — Product Image Classifier

Part 2 builds the image model consumed by Part 3's
`classify_product_image` tool.

### Transfer-learning approach

Fashion-MNIST provides 70,000 28 × 28 grayscale product images in ten apparel,
footwear, and accessory categories. The standard split is preserved: 54,000
training images, 6,000 stratified validation images, and 10,000 untouched test
images.

| Configuration | Value |
| --- | --- |
| Backbone | ImageNet-pretrained ResNet-18 |
| Input transform | Grayscale → 3 channels → 224 × 224 → ImageNet normalization |
| Trainable stage | New 10-class classifier head; frozen backbone |
| Optimizer | Adam, learning rate 0.001 |
| Head-training epochs | 10 |
| Feature caching | Frozen 512-dimensional backbone features |

The feature-extraction model reached 89.60% validation accuracy, above the
80% fine-tuning threshold; late layers were therefore not unfrozen.

### Final evaluation and artifact

| Metric | Result |
| --- | ---: |
| Best validation accuracy | 89.60% |
| Held-out test accuracy | 88.91% |
| Weakest class | Shirt — 64.60% recall |

The largest error patterns are Shirt ↔ T-shirt/top and Shirt ↔ Coat, which is
plausible given the similar upper-body silhouettes at Fashion-MNIST's low
resolution.

The trained state dictionary is committed at
[`models/product_classifier.pt`](models/product_classifier.pt). Five real test
PNGs are committed under [`data/sample_images/`](data/sample_images/), letting
Part 3 perform actual path-based image inference. Full metrics, confusion
matrix, and implementation details are in the
[Part 2 README](part2_image_classifier/README.md).

---

## Part 3 — Grounded Support Agent

Part 3 is a LangGraph workflow that routes each request to one relevant
capability.

```text
Input guard → intent classification
  ├─ policy → FAISS retrieval → groundedness guard → response
  ├─ return_risk → Part 1 tool → response
  └─ product_category → Part 2 tool → response
```

### Local policy retrieval

The local policy knowledge base contains 15 documents split into 30
sentence-level chunks. Chunks keep their parent `document_id`, which permits
retrieval to occur at chunk level while evaluation happens at document level.

| Retrieval component | Implementation |
| --- | --- |
| Embeddings | Local `all-MiniLM-L6-v2` |
| Index | FAISS `IndexFlatIP` over normalized vectors |
| Persisted index | [`part3_support_agent/outputs/index/`](part3_support_agent/outputs/index/) |
| Output per result | Chunk ID, document ID, text, similarity |

### Guardrails and deterministic responses

`MOCK_LLM` generates deterministic, structured responses from retrieved or
tool-produced evidence:

```json
{
  "answer": "...",
  "source": "policy_kb",
  "confidence": 0.0
}
```

Two local guardrails are applied:

- The **input prompt-injection guard** blocks patterns such as “ignore previous
  instructions” before intent routing, retrieval, or tool execution.
- The **groundedness guard** refuses policy answers unless the best retrieved
  similarity is at least 0.60.

Short-term conversation state is managed with LangGraph `MemorySaver` and a
per-conversation `thread_id`: it is retained in the same thread and absent in a
fresh thread.

### Retrieval evaluation

Six policy queries were evaluated by mapping top chunks to parent documents,
deduplicating them, and comparing them with the document-level answer key.
The fixed document-level relevance answer key and per-query scoring arithmetic
are documented in the [Part 3 README](part3_support_agent/README.md).

| Metric | Result |
| --- | ---: |
| Average Precision@3 | 0.3889 |
| Average Recall@3 | 0.8333 |

The complete per-query arithmetic, all ten transcripts, architecture, and
artifact-verification evidence are documented in the
[Part 3 README](part3_support_agent/README.md).

---

## Representative Agent Transcript

The default agent run demonstrates all three supported paths:

```text
POLICY QUESTION
User: How long do I have to return a pair of shoes?
Intent: policy
Response source: policy_kb
Confidence: 0.6879

RETURN-RISK QUESTION
User: What is the return risk for this order?
Intent: return_risk
Response: The predicted return probability is 0.6696, which is High risk.
Source: return_risk_tool

PRODUCT CATEGORY QUESTION
User: What category does this product image belong to?
Intent: product_category
Response: The product is classified as Ankle boot.
Confidence: 0.9945
Source: image_classifier_tool
```

The complete graded evidence is available in
[Part 3 transcripts](part3_support_agent/transcripts/), including policy,
return-risk, image, same-thread, fresh-thread, injection, and ungrounded-policy
tests.

---

## Running the Project

Use Python in a virtual environment from the repository root.

```bash
pip install -r requirements.txt
```

No API key is required for the default configuration.

### Part 1 — Regenerate the data and final artifact

```bash
py part1_return_risk/generate_orders.py
py part1_return_risk/verify_dataset.py
py part1_return_risk/baseline.py
py part1_return_risk/logistic_regression.py
py part1_return_risk/random_forest.py
py part1_return_risk/analysis.py
py part1_return_risk/threshold.py
py part1_return_risk/save_model.py
```

This reproduces `data/orders_dataset.csv`, analysis outputs, and
`models/return_risk_model.pkl`. See the [Part 1 README](part1_return_risk/README.md)
for expected metrics and the exact pipeline explanation.

### Part 2 — Train and evaluate the image classifier

Run these commands from `part2_image_classifier/` so its local module imports
resolve correctly:

```bash
cd part2_image_classifier
py train.py
py evaluate.py
py export_samples.py
```

`torchvision` downloads Fashion-MNIST automatically when required. For
single-image inference, use [`predict.py`](part2_image_classifier/predict.py).
See the [Part 2 README](part2_image_classifier/README.md) for the exact model
and evaluation workflow.

### Part 3 — Run the support agent and regenerate transcripts

From the repository root:

```bash
py -m part3_support_agent.agent.run
py -m part3_support_agent.generate_transcripts
```

Both commands use deterministic `MOCK_LLM` by default, with no API or network
dependency.

---

## Repository Layout

```text
flipkart-order-intelligence/
├── data/
│   ├── orders_dataset.csv
│   └── sample_images/
├── models/
│   ├── return_risk_model.pkl
│   └── product_classifier.pt
├── part1_return_risk/
│   ├── generate_orders.py
│   ├── random_forest.py
│   ├── analysis.py
│   ├── outputs/
│   └── README.md
├── part2_image_classifier/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── export_samples.py
│   ├── outputs/
│   └── README.md
└── part3_support_agent/
    ├── agent/
    ├── knowledge/
    ├── retrieval/
    ├── tools/
    ├── evaluation/
    ├── verification/
    ├── transcripts/
    ├── outputs/index/
    └── README.md
```

## Acceptance-Criteria Coverage

| Requirement group | Status | Evidence |
| --- | --- | --- |
| Exact Part 1 data, leakage-safe ML, modeling, and interpretation | ✅ | [Part 1 README](part1_return_risk/README.md) |
| Saved Part 1 RF artifact and model-specific operating threshold | ✅ | [`return_risk_model.pkl`](models/return_risk_model.pkl) |
| Fashion-MNIST transfer learning and final evaluation | ✅ | [Part 2 README](part2_image_classifier/README.md) |
| Saved image model and real test PNGs | ✅ | [`product_classifier.pt`](models/product_classifier.pt), [samples](data/sample_images/) |
| Local RAG, FAISS, LangGraph routing, state, and guardrails | ✅ | [Part 3 README](part3_support_agent/README.md) |
| Final agent conversations and document-level retrieval evaluation | ✅ | [transcripts](part3_support_agent/transcripts/), [evaluation](part3_support_agent/evaluation/retrieval_eval.py) |

## Conclusion

> **Project complete.** Part 1 supplies a real return-risk model, Part 2
> supplies a real product-image classifier, and Part 3 orchestrates both with
> a grounded local policy-retrieval workflow. The repository contains the saved
> artifacts, evaluations, and transcript evidence needed to run and review the
> connected system.
