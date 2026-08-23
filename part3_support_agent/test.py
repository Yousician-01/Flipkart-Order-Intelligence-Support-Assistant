from retrieval.retriever import PolicyRetriever


retriever = PolicyRetriever()

queries = [
    "How long do I have to return a pair of shoes?",
    "When will I receive my COD refund?",
    "How long does standard delivery take?",
]


for query in queries:

    print("\n" + "=" * 70)
    print(f"QUERY: {query}")
    print("=" * 70)

    results = retriever.retrieve(
        query,
        top_k=3,
    )

    for rank, result in enumerate(results, start=1):

        print(
            f"\n#{rank}"
            f" | similarity={result.similarity:.4f}"
            f" | document={result.document_id}"
            f" | chunk={result.chunk_id}"
        )

        print(f"  {result.text}")