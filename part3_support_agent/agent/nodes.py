import re

from .state import AgentState

from part3_support_agent.retrieval.retriever import (
    PolicyRetriever,
)

from part3_support_agent.tools.return_risk import (
    check_return_risk,
)

from part3_support_agent.tools.product_classifier import (
    classify_product_image,
)

# Intent

def intent_node(state: AgentState) -> AgentState:
    """
    Determine the user's support intent.

    Initial implementation is intentionally simple.
    The few-shot LLM-driven intent classification will be
    added during Task 6.
    """

    user_input = state["user_input"].lower()

    if any(
        word in user_input
        for word in [
            "return risk",
            "risk of return",
            "likely to return",
            "return probability",
        ]
    ):
        intent = "return_risk"

    elif any(
        word in user_input
        for word in [
            "image",
            "category",
            "classify",
            "what product",
            "product type",
        ]
    ):
        intent = "product_category"

    else:
        intent = "policy"

    return {
        **state,
        "intent": intent
    }

# Policy Retrival

def policy_retrieval_node(
    state: AgentState,
) -> AgentState:

    retriever = PolicyRetriever()

    results = retriever.retrieve(
        state["user_input"],
        top_k=3,
    )

    retrieved_chunks = [
        {
            "chunk_id": result.chunk_id,
            "document_id": result.document_id,
            "text": result.text,
            "similarity": result.similarity,
        }
        for result in results
    ]

    return {
        **state,
        "retrieved_chunks": retrieved_chunks,
    }

# Return Risk

def return_risk_node(
    state: AgentState,
) -> AgentState:
    
    order_features = state.get(
        "order_features"
    )

    if not order_features:
        return {
            **state,
            "tool_result": {
                "error": (
                    "Order features are required "
                    "for return-risk analysis."
                )
            },
        }

    result = check_return_risk(
        order_features
    )

    return {
        **state,
        "tool_result": result,
    }

# Product Classification

def product_category_node(
    state: AgentState,
) -> AgentState:

    image_path = state.get(
        "image_path"
    )

    if not image_path:
        return {
            **state,
            "tool_result": {
                "error": (
                    "An image path is required "
                    "for product classification."
                )
            },
        }

    result = classify_product_image(
        image_path
    )

    return {
        **state,
        "tool_result": result,
    }

# Temporary Response Node 

def response_node(
    state: AgentState,
) -> AgentState:
    """
    Temporary response node.

    MOCK_LLM and structured JSON generation will be
    implemented in a later step.
    """

    return {
        **state,
        "response": {
            "answer": "Temporary response.",
            "source": "policy_kb",
            "confidence": 0.0,
        },
    }
