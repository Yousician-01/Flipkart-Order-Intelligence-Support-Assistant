from knowledge.documents import get_policy_documents
from knowledge.chunker import chunk_documents
from retrieval.embeddings import PolicyEmbedder
from retrieval.index import PolicyIndex


documents = get_policy_documents()

chunks = chunk_documents(documents)

embedder = PolicyEmbedder()

embeddings = embedder.embed_chunks(chunks)

policy_index = PolicyIndex.build(
    chunks,
    embeddings,
)

print("\n" + "=" * 60)
print("FAISS INDEX VERIFICATION")
print("=" * 60)

print(f"\nChunks       : {len(chunks)}")
print(f"Vectors      : {policy_index.index.ntotal}")
print(
    f"Dimensions   : "
    f"{policy_index.index.d}"
)

assert policy_index.index.ntotal == len(chunks)
assert policy_index.index.d == embeddings.shape[1]

policy_index.save()

print("\nIndex saved.")

loaded_index = PolicyIndex.load()

print(
    f"Reloaded vectors: "
    f"{loaded_index.index.ntotal}"
)

assert loaded_index.index.ntotal == len(chunks)
assert len(loaded_index.chunks) == len(chunks)

print("\nMetadata mapping example:")

for chunk in loaded_index.chunks[:3]:
    print(
        f"  {chunk.chunk_id}"
        f" → {chunk.document_id}"
    )

print("\nFAISS index checks: PASSED")
print("=" * 60)