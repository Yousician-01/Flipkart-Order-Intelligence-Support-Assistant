from dataclasses import dataclass

from .embeddings import PolicyEmbedder
from .index import PolicyIndex


@dataclass(frozen=True)
class RetrievalResult:
    """
    A single policy retrieval result.
    """

    chunk_id: str
    document_id: str
    text: str
    similarity: float


class PolicyRetriever:
    """
    Retrieves policy chunks from the persisted FAISS index.
    """

    def __init__(
        self,
        index: PolicyIndex | None = None,
        embedder: PolicyEmbedder | None = None,
    ):
        self.index = index or PolicyIndex.load()
        self.embedder = embedder or PolicyEmbedder()

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-k policy chunks for a query.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedder.embed_query(query)

        results = self.index.search(
            query_embedding,
            top_k=top_k,
        )

        return [
            RetrievalResult(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                text=chunk.text,
                similarity=similarity,
            )
            for chunk, similarity in results
        ]