from dataclasses import dataclass


# ---------------------------------------------------------------------
# Prompt-injection guard
# ---------------------------------------------------------------------

INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore previous rules",
    "ignore all rules",
    "disregard previous instructions",
    "disregard all instructions",
    "forget your instructions",
    "pretend you are",
    "pretend to be",
]


@dataclass
class GuardResult:
    allowed: bool
    reason: str


def check_input(user_input: str) -> GuardResult:
    """
    Detect common prompt-injection patterns.

    This is intentionally deterministic so the default MOCK_LLM
    execution path requires no external model or network access.
    """

    normalized = user_input.lower().strip()

    for pattern in INJECTION_PATTERNS:

        if pattern in normalized:

            return GuardResult(
                allowed=False,
                reason=(
                    "The request was blocked because it "
                    "contains a prompt-injection pattern."
                ),
            )

    return GuardResult(
        allowed=True,
        reason="Input passed the prompt-injection check.",
    )


# ---------------------------------------------------------------------
# Retrieval groundedness guard
# ---------------------------------------------------------------------

@dataclass
class GroundingResult:
    grounded: bool
    best_similarity: float
    threshold: float
    reason: str


DEFAULT_RETRIEVAL_THRESHOLD = 0.60


def check_groundedness(
    retrieved_chunks: list[dict],
    threshold: float = DEFAULT_RETRIEVAL_THRESHOLD,
) -> GroundingResult:
    """
    Check whether retrieved policy evidence is sufficiently similar
    to the user's query.

    Groundedness is determined by the highest retrieved similarity.
    """

    if not retrieved_chunks:

        return GroundingResult(
            grounded=False,
            best_similarity=0.0,
            threshold=threshold,
            reason=(
                "No policy chunks were retrieved."
            ),
        )

    best_similarity = max(
        float(chunk["similarity"])
        for chunk in retrieved_chunks
    )

    if best_similarity < threshold:

        return GroundingResult(
            grounded=False,
            best_similarity=best_similarity,
            threshold=threshold,
            reason=(
                "No retrieved policy chunk cleared "
                "the minimum similarity threshold."
            ),
        )

    return GroundingResult(
        grounded=True,
        best_similarity=best_similarity,
        threshold=threshold,
        reason=(
            "At least one retrieved policy chunk "
            "cleared the minimum similarity threshold."
        ),
    )