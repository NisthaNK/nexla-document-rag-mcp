"""
End-to-end RAG test: retrieve chunks -> generate grounded answer.

Run from the project root:
    PYTHONPATH=. python test_generator.py

Prerequisites:
  1. Indexed chunks in ChromaDB (run test_vector_store.py once).
  2. Ollama running locally with llama3.2 (`ollama pull llama3.2`).
"""

from src.llm.generator import get_generator
from src.retrieval.retriever import get_retriever
from src.retrieval.vector_store import DEFAULT_PERSIST_DIR, get_vector_store

# Natural-language question for the full RAG pipeline
QUESTION = "Who is responsible for the cost of repatriating detainees remains?"

# Optional: limit retrieval to one dataset folder
DATASET_FILTER = "135"

# How many chunks to pass into the generator as context
TOP_K = 5


def print_sources(sources) -> None:
    """Print the source list the generator attached to the answer."""
    if not sources:
        print("  (no sources — empty retrieval)")
        return

    for source in sources:
        print(
            f"  {source.label}  dataset={source.dataset_id}  "
            f"{source.filename}  page {source.page_number}  "
            f"({source.chunk_id})"
        )


def main() -> None:
    # --- Check that ChromaDB has indexed chunks ---
    store = get_vector_store()
    chunk_count = store.count()

    print(f"ChromaDB path: {DEFAULT_PERSIST_DIR}")
    print(f"Chunks in store: {chunk_count}\n")

    if chunk_count == 0:
        print("Vector store is empty. Run test_vector_store.py first.")
        return

    print(f"Question: {QUESTION!r}")
    if DATASET_FILTER:
        print(f"Dataset filter: {DATASET_FILTER}")
    print(f"Top K: {TOP_K}\n")

    # --- Step 1: retrieve semantically similar chunks ---
    retriever = get_retriever(store=store, top_k=TOP_K)
    retrieval = retriever.retrieve(
        question=QUESTION,
        top_k=TOP_K,
        dataset_id=DATASET_FILTER,
    )

    if not retrieval.results:
        print("No chunks retrieved. Cannot generate an answer.")
        return

    print(f"Retrieved {len(retrieval.results)} chunk(s) for context.\n")

    # --- Step 2: send question + chunks to Ollama for a grounded answer ---
    print("Generating answer (Ollama / llama3.2)...\n")
    generator = get_generator()
    generated = generator.generate_from_retrieval(retrieval)

    # --- Step 3: print the final answer and cited sources ---
    print("=" * 60)
    print("GROUNDED ANSWER")
    print("=" * 60)
    print(generated.answer)
    print()

    print("=" * 60)
    print("CITED SOURCES")
    print("=" * 60)
    print_sources(generated.sources)
    print()

    print(f"(model: {generated.model})")


if __name__ == "__main__":
    main()
