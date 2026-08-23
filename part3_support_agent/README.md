# Part 3 — Flipkart Support Agent

> **Development README — temporary**
>
> This document records the work completed so far while Part 3 is being built.
> It will be replaced by the final Part 3 README once all tasks are complete.

---

## Current Progress

Part 3 builds a user-facing Flipkart Support Agent using LangGraph.

The agent will eventually be able to:

- Answer Flipkart-style policy questions using a local RAG knowledge base.
- Estimate return risk using Part 1's trained Random Forest model.
- Classify product images using Part 2's trained image classifier.
- Maintain short-term conversational state.
- Apply prompt-injection and groundedness guardrails.
- Operate in a deterministic `MOCK_LLM` mode without API keys or network access.

The implementation is being built incrementally rather than creating the complete agent at once.

---

## Work Completed So Far

### 1. Policy Knowledge Base

Created a small synthetic Flipkart-style policy knowledge base containing **15 policy documents** covering areas such as:

- Apparel returns
- Footwear returns
- Electronics returns
- Home-product returns
- Damaged/defective products
- Wrong-item returns
- COD refunds
- Prepaid refunds
- Delivery timelines
- Reverse pickup
- Exchange eligibility
- Non-returnable products

The documents are intentionally short and are authored specifically for this project.

### 2. Sentence-wise Chunking

Each policy document is split sentence-wise.

Current result:

```text
15 policy documents
        ↓
30 sentence-level chunks
```

Every chunk retains its parent document ID:

| Field | Description |
| --- | --- |
| `chunk_id` | Unique identifier for the chunk |
| `document_id` | Identifier of the parent policy document |
| `text` | Chunk content |

This parent mapping is important because retrieval is performed at the chunk
level, while the assignment requires retrieval evaluation at the document level.

### 3. Local Embeddings

Every chunk is embedded using `all-MiniLM-L6-v2`. The model runs locally and
requires no API key.

| Property | Result |
| --- | --- |
| Embedding matrix | 30 × 384 |
| Normalization | L2-normalized |

### 4. FAISS Vector Index

The embeddings are stored in a local FAISS `IndexFlatIP` index. Because the
vectors are normalized, inner-product similarity corresponds to cosine
similarity.

The index and its metadata are persisted as:

```text
outputs/index/
├── policy.index
└── metadata.json
```

The metadata preserves the mapping between FAISS vector positions, chunks, and
parent documents.

### 5. Policy Retriever

`PolicyRetriever` implements the following retrieval pipeline:

```text
User query
   ↓
all-MiniLM-L6-v2
   ↓
FAISS search
   ↓
Top-k chunks
   ↓
chunk ID + document ID + text + similarity
```

The retriever has been verified against policy questions involving footwear
returns, COD refunds, and delivery timelines.

---

## Early Retrieval Evaluation (Task 10)

The assignment defines retrieval evaluation as Task 10, but it is completed
early because retrieval is an independent foundation of the eventual agent.
Before building LangGraph, this establishes whether the following pipeline
retrieves relevant information:

```text
Policy documents → chunks → embeddings → FAISS → retriever
```

### Current Retrieval Evaluation

Six realistic policy queries were evaluated against document-level relevance
answer keys. Retrieved chunks were mapped back to their parent documents and
deduplicated before calculating the metrics, as required by the assignment.
The evaluation includes visible per-query arithmetic.

| Metric | Result |
| --- | ---: |
| Average Precision@3 | 0.3889 |
| Average Recall@3 | 0.8333 |

One query involving a wrong-item return was not successfully retrieved in the
top three results. This remains as a genuine retrieval result rather than
being artificially removed or replaced.

---

## 6. Part 1 — Return Risk Tool

Implemented `check_return_risk(order_features)` as a real model-backed tool
using Part 1's saved Random Forest artifact:

```text
models/return_risk_model.pkl
```

The tool does not retrain or recreate the model. It loads the saved fitted
pipeline and calls `predict_proba()`.

The risk buckets are anchored to Part 1's Random Forest F1-maximizing
threshold, `t*_rf = 0.46`:

| Return probability | Risk bucket |
| --- | --- |
| Probability < 0.46 | Low |
| 0.46 ≤ Probability < 0.61 | Medium |
| Probability ≥ 0.61 | High |

The high-risk cutoff is `0.46 + 0.15 = 0.61`.

### Artifact verification

The saved Part 1 model was independently loaded outside the Part 3 tool and
called directly with the same order features. Both paths produced:

| Output | Result |
| --- | --- |
| Return probability | 0.6696 |
| Risk bucket | High |

> **Answer:** This verifies that the Part 3 tool uses the actual saved Part 1
> model artifact rather than a hardcoded or reimplemented model.

The independent verification script is retained at:

```text
verification/
└── verify_return_risk.py
```

---

## 7. Part 2 — Product Image Classification Tool

Implemented `classify_product_image(image_path)` using Part 2's saved image
classifier:

```text
models/product_classifier.pt
```

The tool recreates the ResNet-18 architecture used in Part 2, loads the saved
weights, applies the same preprocessing pipeline, and runs inference on the
supplied image.

```text
Input image
    ↓
Grayscale → 3 channels
    ↓
Resize → 224 × 224
    ↓
ToTensor
    ↓
ImageNet normalization
    ↓
ResNet-18
    ↓
10-class prediction
```

The tool was tested using the real committed sample image
`data/sample_images/00000_Ankle_boot.png`.

| Output | Result |
| --- | --- |
| Category | Ankle boot |
| Confidence | 0.9945 |

### Artifact verification

The saved Part 2 model was independently loaded and run directly on the same
committed PNG. Direct model inference returned the same category and
confidence: **Ankle boot** at **0.9945**.

> **Answer:** This verifies that the Part 3 tool calls the actual saved Part 2
> classifier.

The independent verification scripts are retained at:

```text
verification/
├── verify_return_risk.py
└── verify_product_classifier.py
```

---

## 8. LangGraph Agent Foundation

The initial LangGraph structure has been implemented. The graph contains five
nodes and uses a conditional edge to branch according to detected intent.

```text
START
  ↓
Intent
  ↓
Conditional Routing
  ├── Policy Retrieval
  ├── Return Risk
  └── Product Classification
          ↓
      Response
          ↓
         END
```

The graph therefore has more than the required four nodes.

| Intent | Graph branch | Real component |
| --- | --- | --- |
| `policy` | Policy Retrieval | `PolicyRetriever` |
| `return_risk` | Return Risk | `check_return_risk()` |
| `product_category` | Product Classification | `classify_product_image()` |

All three branches have been tested successfully with real outputs.

---

## 9. Short-Term Conversational State

Short-term conversational state uses LangGraph's `MemorySaver` checkpointer
and conversation-specific `thread_id` values. State is retained within a
conversation and reset for a new thread.

This behavior was independently verified with the return-risk tool.

### Same conversation

| Turn | Message / result |
| --- | --- |
| 1 | User: “What is the return risk for this order?” |
| 1 result | `return_probability = 0.6696`; `risk_bucket = High` |
| 2 | User: “Tell me about the result from before.” |
| 2 result | Previous tool result remains available: `0.6696`, `High` |

### Fresh conversation

A graph invocation using a different `thread_id` was started with the same
follow-up-style message: “Tell me about the result from before.” The previous
tool result was `None`.

> **Answer:** State is retained within one conversation but is not carried into
> a newly started conversation.

The intent classifier used for this early graph verification is temporary. The
final intent-classification mechanism will be implemented during the
prompt-engineering stage using the required few-shot examples.

---

## Current Status

| Component | Status |
| --- | --- |
| Policy Knowledge Base | ✅ |
| Sentence-wise Chunking | ✅ |
| Local Embeddings | ✅ |
| FAISS Index | ✅ |
| Policy Retriever | ✅ |
| Retrieval Evaluation | ✅ |
| Part 1 Return Risk Tool | ✅ |
| Part 1 Artifact Verification | ✅ |
| Part 2 Image Classifier | ✅ |
| Part 2 Artifact Verification | ✅ |
| LangGraph Structure | ✅ |
| Conditional Routing | ✅ |
| Real Tool Integration | ✅ |
| Short-term State | ✅ |
| Fresh Conversation Reset | ✅ |

The remaining work is the final agent layer:

```text
Prompt Engineering
    ↓
Intent Classification
    ↓
MOCK_LLM
    ↓
Structured JSON Responses
    ↓
Prompt-Injection Guardrail
    ↓
Groundedness Guardrail
    ↓
8+ Test Conversations
    ↓
Saved Transcripts
    ↓
Final README
```

> **Note:** This README remains a temporary development record. It will be
> replaced by the final Part 3 README after all requirements and acceptance
> criteria have been completed.
