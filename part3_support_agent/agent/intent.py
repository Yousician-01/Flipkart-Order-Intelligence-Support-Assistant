VALID_INTENTS = {
    "policy",
    "return_risk",
    "product_category",
}


def classify_intent(
    user_input: str,
    conversation_state: dict | None = None,
) -> str:
    """
    Deterministic intent classification used by MOCK_LLM mode.

    The classifier uses the intent categories and few-shot
    examples defined in prompts.py and can use existing
    conversation state to interpret follow-up requests.

    No network calls or API keys are required.
    """

    text = user_input.lower().strip()

    # Product-category intent
    if any(
        phrase in text
        for phrase in [
            "product image",
            "image",
            "classify this",
            "what category",
            "product category",
            "what product",
        ]
    ):
        return "product_category"

    # Return-risk intent
    if any(
        phrase in text
        for phrase in [
            "return risk",
            "risk of return",
            "return probability",
            "likely to be returned",
            "likely to return",
            "chance of return",
        ]
    ):
        return "return_risk"

    # Conversational follow-up
    if conversation_state:
        previous_intent = conversation_state.get(
            "intent"
        )

        if previous_intent in VALID_INTENTS:
            if any(
                phrase in text
                for phrase in [
                    "why",
                    "explain",
                    "what about",
                    "tell me more",
                    "what does that mean",
                    "the result",
                    "before",
                ]
            ):
                return previous_intent

    # Default
    return "policy"