"""
Retriever for a RAG (Retrieval-Augmented Generation) pipeline.

Takes a user question, finds the most relevant document chunks in ChromaDB,
and returns structured results you can pass to an LLM as context.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.retrieval.embeddings import embed_text
from src.retrieval.vector_store import VectorStore, get_vector_store

# Default number of chunks to return per question
DEFAULT_TOP_K = 5


@dataclass
class RetrievedChunk:
    """One semantically matched chunk from the vector store."""

    rank: int
    chunk_id: str
    dataset_id: str
    filename: str
    page_number: int
    text: str
    distance: float


@dataclass
class RetrievalResult:
    """Full response from a single retrieve() call."""

    question: str
    top_k: int
    dataset_id: str | None
    results: list[RetrievedChunk]

    def to_dict(self) -> dict:
        """Convert to a plain dict (handy for JSON or logging)."""
        return asdict(self)


class Retriever:
    """
    High-level retrieval interface for RAG.

    Wraps VectorStore + embeddings so the rest of your app only needs:
        retriever = Retriever()
        result = retriever.retrieve("What is repatriation policy?")
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.store = store or get_vector_store()
        self.default_top_k = top_k

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        dataset_id: str | None = None,
    ) -> RetrievalResult:
        """
        Answer: "Which stored chunks best match this question?"

        Steps:
          1. Embed the question text into a vector.
          2. Query ChromaDB for nearest chunk vectors.
          3. Return ranked chunks with source metadata.
        """
        question = question.strip()
        if not question:
            return RetrievalResult(
                question="",
                top_k=top_k or self.default_top_k,
                dataset_id=dataset_id,
                results=[],
            )

        k = top_k if top_k is not None else self.default_top_k

        # Step 1: same embedding model used when chunks were indexed
        query_embedding = embed_text(question)

        # Step 2: semantic search in Chroma (optional filter by dataset folder)
        raw_hits = self.store.search(
            query_embedding=query_embedding,
            n_results=k,
            dataset_id=dataset_id,
        )

        # Step 3: normalize into stable, easy-to-use objects
        chunks = self._format_hits(raw_hits)

        return RetrievalResult(
            question=question,
            top_k=k,
            dataset_id=dataset_id,
            results=chunks,
        )

    def _format_hits(self, raw_hits: list[dict]) -> list[RetrievedChunk]:
        """Map VectorStore search output into RetrievedChunk records."""
        formatted: list[RetrievedChunk] = []

        for rank, hit in enumerate(raw_hits, start=1):
            meta = hit.get("metadata") or {}

            formatted.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=str(meta.get("chunk_id", hit.get("chunk_id", ""))),
                    dataset_id=str(meta.get("dataset_id", "")),
                    filename=str(meta.get("filename", "")),
                    page_number=int(meta.get("page_number", 0)),
                    text=str(hit.get("text", "")),
                    distance=float(hit.get("distance", 0.0)),
                )
            )

        return formatted


def get_retriever(
    store: VectorStore | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> Retriever:
    """Create a Retriever instance (shared store, configurable top_k)."""
    return Retriever(store=store, top_k=top_k)


def retrieve(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    dataset_id: str | None = None,
    store: VectorStore | None = None,
) -> RetrievalResult:
    """
    One-shot helper — retrieve without building a Retriever yourself.

    Example:
        result = retrieve("immigration detainee burial costs", top_k=3, dataset_id="135")
    """
    return get_retriever(store=store, top_k=top_k).retrieve(
        question=question,
        top_k=top_k,
        dataset_id=dataset_id,
    )


if __name__ == "__main__":
    # Demo: assumes chunks are already stored (run test_vector_store.py first)
    demo_question = "Who pays for repatriation of detainees remains?"
    demo_dataset = "135"

    retriever = get_retriever()
    result = retriever.retrieve(
        question=demo_question,
        top_k=3,
        dataset_id=demo_dataset,
    )

    print(f"Question: {result.question}")
    print(f"Dataset filter: {result.dataset_id}")
    print(f"Returned: {len(result.results)} chunk(s)\n")

    for chunk in result.results:
        print(
            f"  #{chunk.rank}  distance={chunk.distance:.4f}  "
            f"[{chunk.dataset_id}] {chunk.filename} p.{chunk.page_number}"
        )
        print(f"      {chunk.text[:100]!r}...")
        print()
