"""
Test script for the RAG retriever.

Run from the project root:
    PYTHONPATH=. python test_retriever.py

Prerequisite: index chunks first (e.g. run test_vector_store.py once).
"""

from src.retrieval.retriever import RetrievedChunk, get_retriever
from src.retrieval.vector_store import DEFAULT_PERSIST_DIR, get_vector_store

# Natural-language question to send to the retriever
QUESTION = "Who is responsible for the cost of repatriating detainees remains?"

# Optional: search only one dataset folder under data/data
DATASET_FILTER = "135"

# How many top matches to return
TOP_K = 5

# Characters of chunk text to show per result
TEXT_PREVIEW_LENGTH = 250


def print_chunk(chunk: RetrievedChunk) -> None:
    """Print one ranked retrieval result with metadata and a text preview."""
    text_preview = chunk.text[:TEXT_PREVIEW_LENGTH]

    print(f"Rank {chunk.rank}")
    print(f"  Distance:    {chunk.distance:.4f}  (lower = closer match)")
    print(f"  Chunk id:    {chunk.chunk_id}")
    print(f"  Dataset id:  {chunk.dataset_id}")
    print(f"  Filename:    {chunk.filename}")
    print(f"  Page number: {chunk.page_number}")
    print(f"  Text preview:\n{text_preview}")
    print("-" * 60)


def main() -> None:
    # Load the persistent ChromaDB collection (created by test_vector_store.py)
    store = get_vector_store()
    chunk_count = store.count()

    print(f"ChromaDB path: {DEFAULT_PERSIST_DIR}")
    print(f"Chunks in store: {chunk_count}\n")

    if chunk_count == 0:
        print("Vector store is empty. Run test_vector_store.py first to index PDFs.")
        return

    # Retriever wraps VectorStore + question embedding + semantic search
    retriever = get_retriever(store=store, top_k=TOP_K)

    print(f"Question: {QUESTION!r}")
    if DATASET_FILTER:
        print(f"Dataset filter: {DATASET_FILTER}")
    print(f"Top K: {TOP_K}\n")

    # Embed the question and fetch the nearest chunks from ChromaDB
    result = retriever.retrieve(
        question=QUESTION,
        top_k=TOP_K,
        dataset_id=DATASET_FILTER,
    )

    if not result.results:
        print("No matches found. Try another question or remove DATASET_FILTER.")
        return

    print(f"Retrieved {len(result.results)} chunk(s):\n")

    for chunk in result.results:
        print_chunk(chunk)


if __name__ == "__main__":
    main()
