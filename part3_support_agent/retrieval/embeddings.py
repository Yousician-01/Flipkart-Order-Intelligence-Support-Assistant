from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from part3_support_agent.knowledge.chunker import PolicyChunk


MODEL_NAME = "all-MiniLM-L6-v2"

class PolicyEmbedder:
    """
    Local sentence-transformer used to embed policy chunks.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_chunks(
        self,
        chunks: list[PolicyChunk],
    ) -> np.ndarray:
        """
        Convert policy chunks into normalized embedding vectors.

        Returns:
            NumPy array with shape:
            (number_of_chunks, embedding_dimension)
        """

        texts = [chunk.text for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single user query using the same model.
        """

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.astype(np.float32)