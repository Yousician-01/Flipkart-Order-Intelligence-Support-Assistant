from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState

from .nodes import (
    intent_node,
    policy_retrieval_node,
    return_risk_node,
    product_category_node,
    response_node,
    input_guard_node,
    groundedness_node,
)

# Routing after input guard

def route_after_input_guard(state: AgentState) -> str:
    """
    Decide whether the request should continue to intent classification
    or be blocked by the input-side prompt-injection guard.
    """

    if state.get("input_blocked", False):
        return "blocked"

    return "intent"

# Routing after intent classification

def route_by_intent(state: AgentState) -> str:
    """
    Route the request to the capability corresponding to the
    classified intent.
    """

    intent = state.get("intent")

    if intent == "policy":
        return "policy"

    if intent == "return_risk":
        return "return_risk"

    if intent == "product_category":
        return "product_category"

    # Safe fallback
    return "policy"

# Build graph

def build_graph():

    graph = StateGraph(AgentState)

    # Nodes

    graph.add_node(
        "input_guard",
        input_guard_node,
    )

    graph.add_node(
        "intent",
        intent_node,
    )

    graph.add_node(
        "policy",
        policy_retrieval_node,
    )

    graph.add_node(
        "return_risk",
        return_risk_node,
    )

    graph.add_node(
        "product_category",
        product_category_node,
    )

    graph.add_node(
        "groundedness",
        groundedness_node,
    )

    graph.add_node(
        "response",
        response_node,
    )

     
    # START → INPUT GUARD
     

    graph.add_edge(
        START,
        "input_guard",
    )
     
    # INPUT GUARD → INTENT / BLOCKED RESPONSE

    graph.add_conditional_edges(
        "input_guard",
        route_after_input_guard,
        {
            "intent": "intent",
            "blocked": "response",
        },
    )
     
    # INTENT → BRANCH
     
    graph.add_conditional_edges(
        "intent",
        route_by_intent,
        {
            "policy": "policy",
            "return_risk": "return_risk",
            "product_category": "product_category",
        },
    )

    # POLICY → GROUNDEDNESS
     
    graph.add_edge(
        "policy",
        "groundedness",
    )

    # TOOL BRANCHES → RESPONSE
    
    graph.add_edge(
        "return_risk",
        "response",
    )

    graph.add_edge(
        "product_category",
        "response",
    )

    # GROUNDEDNESS → RESPONSE

    graph.add_edge(
        "groundedness",
        "response",
    )
     
    # RESPONSE → END

    graph.add_edge(
        "response",
        END,
    )
     
    # CHECKPOINTING 

    checkpointer = MemorySaver()

    return graph.compile(
        checkpointer=checkpointer,
    )