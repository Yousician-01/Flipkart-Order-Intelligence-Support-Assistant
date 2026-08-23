# Flipkart Order Intelligence & Support Assistant

An end-to-end machine learning and agentic AI system for Flipkart-style order support workflows.

The project combines three connected capabilities:

1. **Return-risk prediction** — estimate whether an order is likely to be returned.
2. **Product-image classification** — identify the category of a product image using transfer learning.
3. **Support agent** — a LangGraph-based assistant that combines both trained models with a retrieval-augmented policy knowledge base.

The three parts are intentionally connected. Parts 1 and 2 produce trained model artifacts that are consumed as real callable tools by Part 3.

## Project Overview

E-commerce platforms generate large amounts of structured order data and
unstructured product information. This project explores how multiple AI/ML
systems can be combined to turn that data into actionable intelligence.

The project is being developed in three major parts:

```text
PART 1
Return Risk Prediction
        ↓
Predict whether an order is likely to be returned

PART 2
Product Image Classification
        ↓
Understand and classify product images

PART 3
Order Intelligence Agent
        ↓
Combine the models into an intelligent system
```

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