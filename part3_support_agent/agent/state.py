from typing import TypedDict

class AgentState(TypedDict, total=False):
    # Current user message
    user_input: str

    # Intent classification
    intent: str

    # Return-risk tool input
    order_features: dict

    # Product-classification tool input
    image_path: str

    # RAG retrieval output
    retrieved_chunks: list[dict]

    # Groundedness configuration
    retrieval_threshold: float

    # Tool output
    tool_result: dict | None

    # Final structured response
    response: dict | None

    # Input guard
    input_blocked: bool
    input_guard_reason: str | None

    # Groundedness guard
    grounding_result: dict | None
