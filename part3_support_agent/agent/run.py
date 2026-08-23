from .graph import build_graph


def main():

    graph = build_graph()

     
    # CONVERSATION 1 — SAME THREAD
     

    conversation_config = {
        "configurable": {
            "thread_id": "conversation_1"
        }
    }

    turn_1 = graph.invoke(
        {
            "user_input": (
                "What is the return risk for this order?"
            ),
            "order_features": {
                "product_category": "Apparel",
                "price_inr": 1499,
                "discount_pct": 30,
                "payment_method": "COD",
                "customer_tenure_days": 180,
                "num_previous_orders": 8,
                "num_previous_returns": 3,
                "delivery_distance_km": 120,
                "delivery_days": 6,
                "is_weekend_order": 1,
                "rating_given": None,
            },
        },
        conversation_config,
    )

    print("\nSAME CONVERSATION — TURN 1")
    print("-" * 50)

    print("User: What is the return risk for this order?")

    print(f"Intent: {turn_1.get('intent')}")
    print(f"Tool result: {turn_1.get('tool_result')}")
     
    # TURN 2 — SAME THREAD

    turn_2 = graph.invoke(
        {
            "user_input": (
                "Tell me about the result from before."
            ),
        },
        conversation_config,
    )

    print("SAME CONVERSATION — TURN 2")
    print("-" * 50)

    print("User: Tell me about the result from before.")

    print(f"Intent: {turn_2.get('intent')}")
    print(
        f"Tool result still in state: "
        f"{turn_2.get('tool_result')}"
    )

    # CONVERSATION 2 — FRESH THREAD

    fresh_config = {
        "configurable": {
            "thread_id": "conversation_2"
        }
    }

    fresh_turn = graph.invoke(
        {
            "user_input": (
                "Tell me about the result from before."
            ),
        },
        fresh_config,
    )


    print("\nFRESH CONVERSATION")
    print("-" * 50)

    print("User: Tell me about the result from before.")

    print(f"Intent: {fresh_turn.get('intent')}")
    print(
        f"Tool result in fresh state: "
        f"{fresh_turn.get('tool_result')}"
    )


if __name__ == "__main__":
    main()