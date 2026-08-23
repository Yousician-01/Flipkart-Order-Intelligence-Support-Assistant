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
