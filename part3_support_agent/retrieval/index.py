from dataclasses import asdict
from pathlib import Path
import json

import faiss
import numpy as np

from part3_support_agent.knowledge.chunker import PolicyChunk


INDEX_DIR = Path("part3_support_agent/outputs/index")

INDEX_PATH = INDEX_DIR / "policy.index"
METADATA_PATH = INDEX_DIR / "metadata.json"


class PolicyIndex:
    """
    FAISS vector index for policy chunks.

    Each FAISS vector position corresponds to exactly one
    PolicyChunk stored in the metadata file at the same index.
    """

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[PolicyChunk],
    ):
        self.index = index
        self.chunks = chunks

    @classmethod
    def build(
        cls,
        chunks: list[PolicyChunk],
        embeddings: np.ndarray,
    ):
        """
        Build a FAISS inner-product index over normalized
        policy embeddings.

        Because the embeddings are L2-normalized,
        inner product corresponds to cosine similarity.
        """

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)

        index.add(embeddings)

        return cls(
            index=index,
            chunks=chunks,
        )

    def save(self):
        """
        Persist the FAISS index and chunk metadata.
        """

        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(INDEX_PATH))

        metadata = [asdict(chunk) for chunk in self.chunks]

        with open(METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls):
        """
        Load a previously persisted policy index.
        """

        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}"
            )

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Metadata not found: {METADATA_PATH}"
            )

        index = faiss.read_index(str(INDEX_PATH))

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        chunks = [PolicyChunk(**item) for item in metadata]

        if index.ntotal != len(chunks):
            raise ValueError(
                "FAISS index size does not match metadata."
            )

        return cls(index=index, chunks=chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ):
        """
        Search the FAISS index.

        Returns:
            List of tuples:
            (PolicyChunk, similarity_score)
        """

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(
                np.float32
            )

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            results.append(
                (
                    self.chunks[index],
                    float(score),
                )
            )

        return results