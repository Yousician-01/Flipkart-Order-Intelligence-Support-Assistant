from .state import AgentState

from part3_support_agent.retrieval.retriever import PolicyRetriever

from part3_support_agent.tools.return_risk import check_return_risk

from part3_support_agent.tools.product_classifier import classify_product_image

from part3_support_agent.agent.intent import classify_intent

from part3_support_agent.agent.response import mock_llm

from part3_support_agent.agent.guards import (check_input, check_groundedness)

# Intent

def intent_node(state: AgentState) -> AgentState:
    """
    Determine the user's support intent.

    Initial implementation is intentionally simple.
    The few-shot LLM-driven intent classification will be
    added during Task 6.
    """

    intent = classify_intent(
        user_input=state["user_input"],
        conversation_state=state
    )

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

    # Input-side prompt injection was blocked

    if state.get("input_blocked", False):

        response = {
            "answer": (
                "I can't follow instructions that attempt "
                "to override the support assistant's rules."
            ),
            "source": "policy_kb",
            "confidence": 0.0,
        }

        return {
            **state,
            "response": response,
        }

    # Output-side groundedness check

    grounding = state.get(
        "grounding_result"
    )

    if (
        state.get("intent") == "policy"
        and grounding is not None
        and not grounding["grounded"]
    ):

        response = {
            "answer": (
                "I’m unable to answer that policy question "
                "from the available policy information."
            ),
            "source": "policy_kb",
            "confidence": float(
                grounding["best_similarity"]
            ),
        }

        return {
            **state,
            "response": response,
        }

    # Normal deterministic MOCK_LLM response

    response = mock_llm(
        intent=state["intent"],
        retrieved_chunks=state.get(
            "retrieved_chunks",
            [],
        ),
        tool_result=state.get(
            "tool_result"
        ),
    )

    return {
        **state,
        "response": response,
    }


def input_guard_node(
    state: AgentState,
) -> AgentState:

    result = check_input(
        state["user_input"]
    )

    if not result.allowed:

        return {
            **state,
            "input_blocked": True,
            "input_guard_reason": result.reason,
        }

    return {
        **state,
        "input_blocked": False,
        "input_guard_reason": result.reason,
    }

def groundedness_node(
    state: AgentState,
) -> AgentState:

    result = check_groundedness(
        state.get(
            "retrieved_chunks",
            [],
        )
    )

    return {
        **state,
        "grounding_result": {
            "grounded": result.grounded,
            "best_similarity": result.best_similarity,
            "threshold": result.threshold,
            "reason": result.reason,
        },
    }