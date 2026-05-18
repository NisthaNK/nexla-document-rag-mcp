"""
ChromaDB vector store for document retrieval.

Persists chunk embeddings + text + metadata on disk so you can
run semantic search across your corpus without re-embedding every time.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db"
DEFAULT_COLLECTION_NAME = "document_chunks"


def _build_metadata(chunk: dict) -> dict:
    """
    Chroma metadata must be simple types (str, int, float, bool).

    We store the fields needed to trace a search hit back to its source PDF page.
    """
    return {
        "dataset_id": str(chunk["dataset_id"]),
        "filename": str(chunk["filename"]),
        "page_number": int(chunk["page_number"]),
        "chunk_id": str(chunk["chunk_id"]),
    }


def _format_search_results(results: dict) -> list[dict]:
    """
    Turn Chroma's nested query response into a flat list of dicts.

    Chroma returns one list per query, so we read index [0] for a single search.
    """
    if not results["ids"] or not results["ids"][0]:
        return []

    formatted: list[dict] = []

    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i] if results.get("distances") else None

        formatted.append(
            {
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i] if results.get("documents") else "",
                "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                "distance": distance,
            }
        )

    return formatted


class VectorStore:
    """
    Thin wrapper around a persistent ChromaDB collection.

    Usage:
        store = VectorStore()
        store.add_embedded_chunks(embedded_chunks)
        hits = store.search_text("immigration repatriation", n_results=5)
    """

    def __init__(
        self,
        persist_directory: Path | str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory or DEFAULT_PERSIST_DIR)
        # Create the folder if it does not exist yet
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # PersistentClient writes the database to disk under persist_directory
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        # cosine space pairs well with sentence-transformers semantic vectors
        self.collection: Collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_embedded_chunks(self, embedded_chunks: list[dict]) -> int:
        """
        Store chunks that already have an "embedding" field (from embed_chunks).

        Uses upsert so re-running ingestion updates existing chunk_ids instead of failing.
        """
        if not embedded_chunks:
            return 0

        ids = [chunk["chunk_id"] for chunk in embedded_chunks]
        embeddings = [chunk["embedding"] for chunk in embedded_chunks]
        documents = [chunk["text"] for chunk in embedded_chunks]
        metadatas = [_build_metadata(chunk) for chunk in embedded_chunks]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        return len(embedded_chunks)

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        dataset_id: str | None = None,
    ) -> list[dict]:
        """
        Find the most similar stored chunks to a query vector.

        Args:
            query_embedding: Vector from embed_text() or embed_texts().
            n_results: How many matches to return.
            dataset_id: Optional filter, e.g. only search dataset "135".
        """
        where = {"dataset_id": dataset_id} if dataset_id else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        return _format_search_results(results)

    def search_text(
        self,
        query: str,
        n_results: int = 5,
        dataset_id: str | None = None,
    ) -> list[dict]:
        """
        Embed a natural-language question, then run semantic search.

        Lower distance = closer match (for cosine space in Chroma).
        """
        from src.retrieval.embeddings import embed_text

        query_vector = embed_text(query)
        return self.search(query_vector, n_results=n_results, dataset_id=dataset_id)

    def count(self) -> int:
        """How many chunks are currently stored in the collection."""
        return self.collection.count()

    def reset(self) -> None:
        """Delete all data in this collection (useful during development)."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )


def get_vector_store(
    persist_directory: Path | str | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> VectorStore:
    """Factory helper — same as VectorStore(...) but reads nicely in scripts."""
    return VectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )


if __name__ == "__main__":
    # Minimal demo: index a few embedded chunks, then search
    from src.ingestion.chunker import chunk_pages
    from src.ingestion.parser import DEFAULT_PDF_DIR, parse_pdfs
    from src.retrieval.embeddings import embed_chunks

    pages = parse_pdfs(DEFAULT_PDF_DIR / "135")
    chunks = chunk_pages(pages)[:5]
    embedded = embed_chunks(chunks)

    store = get_vector_store()
    added = store.add_embedded_chunks(embedded)
    print(f"Stored {added} chunk(s). Collection size: {store.count()}")

    query = "repatriation of detainees remains"
    hits = store.search_text(query, n_results=3)

    print(f"\nSearch: {query!r}\n")
    for rank, hit in enumerate(hits, start=1):
        meta = hit["metadata"]
        print(
            f"  {rank}. distance={hit['distance']:.4f} "
            f"[{meta.get('dataset_id')}] {meta.get('filename')} "
            f"p.{meta.get('page_number')} — {hit['text'][:80]!r}..."
        )
