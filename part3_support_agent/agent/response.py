from typing import Any


VALID_SOURCES = {
    "policy_kb",
    "return_risk_tool",
    "image_classifier_tool",
}


def mock_llm(
    *,
    intent: str,
    retrieved_chunks: list[dict] | None = None,
    tool_result: dict | None = None,
) -> dict[str, Any]:
    """
    Deterministic response generator used by MOCK_LLM mode.

    No API calls.
    No network access.
    No external model.

    The function converts grounded retrieval/tool output into
    the required structured response schema.
    """

    retrieved_chunks = retrieved_chunks or []

    # Policy response

    if intent == "policy":

        if not retrieved_chunks:
            return {
                "answer": (
                    "I could not find sufficiently relevant "
                    "information in the policy knowledge base."
                ),
                "source": "policy_kb",
                "confidence": 0.0,
            }

        best_chunk = retrieved_chunks[0]

        return {
            "answer": best_chunk["text"],
            "source": "policy_kb",
            "confidence": float(
                best_chunk["similarity"]
            ),
        }

    # Return-risk response

    if intent == "return_risk":

        if not tool_result:
            return {
                "answer": (
                    "Return-risk information is unavailable "
                    "because the required order information "
                    "was not provided."
                ),
                "source": "return_risk_tool",
                "confidence": 0.0,
            }

        if "error" in tool_result:
            return {
                "answer": tool_result["error"],
                "source": "return_risk_tool",
                "confidence": 0.0,
            }

        probability = tool_result["return_probability"]
        bucket = tool_result["risk_bucket"]

        return {
            "answer": (
                f"The predicted return probability is "
                f"{probability:.4f}, which falls into the "
                f"{bucket} risk category."
            ),
            "source": "return_risk_tool",
            "confidence": probability,
        }

    # Product classification response

    if intent == "product_category":

        if not tool_result:
            return {
                "answer": (
                    "A product image is required to determine "
                    "the product category."
                ),
                "source": "image_classifier_tool",
                "confidence": 0.0,
            }

        if "error" in tool_result:
            return {
                "answer": tool_result["error"],
                "source": "image_classifier_tool",
                "confidence": 0.0,
            }

        category = tool_result["category"]
        confidence = float(
            tool_result["confidence"]
        )

        return {
            "answer": (
                f"The product is classified as "
                f"{category}."
            ),
            "source": "image_classifier_tool",
            "confidence": confidence,
        }

    # Unknown intent

    raise ValueError(
        f"Unsupported intent: {intent}"
    )