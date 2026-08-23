from dataclasses import dataclass

from .documents import PolicyDocument


@dataclass(frozen=True)
class PolicyChunk:
    """
    A sentence-level chunk belonging to one policy document.
    """

    chunk_id: str
    document_id: str
    text: str


def chunk_document(document: PolicyDocument) -> list[PolicyChunk]:
    """
    Split a policy document sentence-wise.

    Each resulting chunk retains the ID of its parent document.
    """

    sentences = [
        sentence.strip()
        for sentence in document.text.split(".")
        if sentence.strip()
    ]

    chunks = []

    for index, sentence in enumerate(sentences, start=1):
        chunks.append(
            PolicyChunk(
                chunk_id=f"{document.document_id}_chunk_{index}",
                document_id=document.document_id,
                text=sentence,
            )
        )

    return chunks


def chunk_documents(
    documents: list[PolicyDocument],
) -> list[PolicyChunk]:
    """
    Chunk every policy document sentence-wise.
    """

    chunks = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks