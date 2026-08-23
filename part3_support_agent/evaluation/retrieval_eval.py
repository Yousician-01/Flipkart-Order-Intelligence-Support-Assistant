from part3_support_agent.retrieval.retriever import PolicyRetriever
from part3_support_agent.evaluation.retrieval_queries import EVALUATION_QUERIES

def evaluate_query(
    retriever: PolicyRetriever,
    query: str,
    relevant_documents: set[str],
    top_k: int = 3,
):
    results = retriever.retrieve(query, top_k=top_k)

    # Map retrieved chunks to parent documents.
    # Preserve retrieval order while removing duplicates.
    retrieved_documents = []

    for result in results:
        if result.document_id not in retrieved_documents:
            retrieved_documents.append(
                result.document_id
            )

    retrieved_set = set(retrieved_documents)

    relevant_retrieved = (retrieved_set & relevant_documents)

    precision = (len(relevant_retrieved) / len(retrieved_documents) if retrieved_documents else 0.0)

    recall = (len(relevant_retrieved) / len(relevant_documents) if relevant_documents else 0.0)

    return {
        "query": query,
        "relevant_documents": relevant_documents,
        "results": results,
        "retrieved_documents": retrieved_documents,
        "relevant_retrieved": relevant_retrieved,
        "precision": precision,
        "recall": recall,
    }


def main():
    retriever = PolicyRetriever()

    precision_scores = []
    recall_scores = []

    print("\nPART 3 — RETRIEVAL EVALUATION")
    print("-" * 50)

    for index, item in enumerate(EVALUATION_QUERIES, start=1):
        evaluation = evaluate_query(
            retriever=retriever,
            query=item["query"],
            relevant_documents=item["relevant_documents"],
            top_k=3,
        )

        precision_scores.append(evaluation["precision"])

        recall_scores.append(evaluation["recall"])

        print(f"\nQUERY {index}")
        print("-" * 50)

        print(f"Query: {evaluation['query']}")

        print(
            "Relevant documents: "
            f"{sorted(evaluation['relevant_documents'])}"
        )

        print("\nRetrieved chunks:")

        for rank, result in enumerate(evaluation["results"], start=1):
            print(
                f"  #{rank} "
                f"{result.chunk_id} "
                f"→ {result.document_id} "
                f"(similarity={result.similarity:.4f})"
            )

        print(
            "\nRetrieved documents after "
            "chunk → document mapping + deduplication:"
        )

        print(
            f"  {evaluation['retrieved_documents']}"
        )

        print(
            "\nRelevant retrieved documents:"
        )

        print(
            f"  {sorted(evaluation['relevant_retrieved'])}"
        )

        print(
            "\nPrecision@3 = "
            f"{len(evaluation['relevant_retrieved'])}"
            f"/"
            f"{len(evaluation['retrieved_documents'])}"
            f" = "
            f"{evaluation['precision']:.4f}"
        )

        print(
            "Recall@3    = "
            f"{len(evaluation['relevant_retrieved'])}"
            f"/"
            f"{len(evaluation['relevant_documents'])}"
            f" = "
            f"{evaluation['recall']:.4f}"
        )

    average_precision = (sum(precision_scores) / len(precision_scores))

    average_recall = (sum(recall_scores) / len(recall_scores))

    print("\nAVERAGE RETRIEVAL METRICS")
    print("-" * 50)

    print(
        "\nPrecision@3 average:"
        f" ({' + '.join(f'{x:.4f}' for x in precision_scores)})"
        f" / {len(precision_scores)}"
        f" = {average_precision:.4f}"
    )

    print(
        "Recall@3 average:"
        f" ({' + '.join(f'{x:.4f}' for x in recall_scores)})"
        f" / {len(recall_scores)}"
        f" = {average_recall:.4f}"
    )


if __name__ == "__main__":
    main()