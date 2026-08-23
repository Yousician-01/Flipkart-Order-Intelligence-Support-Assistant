from langgraph.checkpoint.memory import MemorySaver 
from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from .state import AgentState

from .nodes import (
    intent_node,
    policy_retrieval_node,
    return_risk_node,
    product_category_node,
    response_node,
)


def route_by_intent(
    state: AgentState,
) -> str:

    intent = state.get(
        "intent",
        "policy",
    )

    if intent == "return_risk":
        return "return_risk"

    if intent == "product_category":
        return "product_category"

    return "policy"


def build_graph():

    graph = StateGraph(
        AgentState
    )

    # Nodes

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
        "response",
        response_node,
    )

    # Entry

    graph.add_edge(
        START,
        "intent",
    )

    # Conditional routing

    graph.add_conditional_edges(
        "intent",
        route_by_intent,
        {
            "policy": "policy",
            "return_risk": "return_risk",
            "product_category": "product_category",
        },
    )

    # Branches → response

    graph.add_edge(
        "policy",
        "response",
    )

    graph.add_edge(
        "return_risk",
        "response",
    )

    graph.add_edge(
        "product_category",
        "response",
    )

    # End

    graph.add_edge(
        "response",
        END,
    )

    # Short Term Conversational Memory

    checkpointer = MemorySaver()

    return graph.compile(checkpointer=checkpointer)