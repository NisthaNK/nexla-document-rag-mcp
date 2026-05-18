"""
Test script: parse -> chunk -> embed -> store in ChromaDB -> search.

Run from the project root:
    PYTHONPATH=. python test_vector_store.py

The first run may download the embedding model (all-MiniLM-L6-v2).
"""

from src.ingestion.chunker import chunk_pages
from src.ingestion.parser import DEFAULT_PDF_DIR, parse_pdfs
from src.retrieval.embeddings import DEFAULT_MODEL, embed_chunks
from src.retrieval.vector_store import DEFAULT_PERSIST_DIR, get_vector_store

# One dataset keeps the test fast; set to None to index all of data/data
SAMPLE_DATASET = "135"

# Natural-language question for semantic search
SEARCH_QUERY = "repatriation of immigration detainees remains"

# How many nearest chunks to retrieve
TOP_K = 5

# Characters of chunk text to print per search hit
TEXT_PREVIEW_LENGTH = 250


def print_search_hit(rank: int, hit: dict) -> None:
    """Pretty-print one result from VectorStore.search_text()."""
    meta = hit["metadata"]
    distance = hit["distance"]
    text_preview = hit["text"][:TEXT_PREVIEW_LENGTH]

    print(f"Rank {rank}")
    print(f"  Distance:    {distance:.4f}  (lower = closer match in cosine space)")
    print(f"  Chunk id:    {meta.get('chunk_id')}")
    print(f"  Dataset id:  {meta.get('dataset_id')}")
    print(f"  Filename:    {meta.get('filename')}")
    print(f"  Page number: {meta.get('page_number')}")
    print(f"  Text preview:\n{text_preview}")
    print("-" * 60)


def main() -> None:
    # --- Step 1: parse PDFs into page records ---
    if SAMPLE_DATASET is not None:
        pdf_root = DEFAULT_PDF_DIR / SAMPLE_DATASET
        print(f"Parsing PDFs in: {pdf_root}\n")
        pages = parse_pdfs(pdf_root)
    else:
        print(f"Parsing all PDFs under: {DEFAULT_PDF_DIR}\n")
        pages = parse_pdfs()

    if not pages:
        print("No pages extracted.")
        return

    print(f"Pages parsed: {len(pages)}")

    # --- Step 2: split pages into retrieval-sized chunks ---
    chunks = chunk_pages(pages)

    if not chunks:
        print("No chunks created.")
        return

    print(f"Chunks created: {len(chunks)}")

    # --- Step 3: turn chunk text into embedding vectors ---
    print(f"\nEmbedding chunks with {DEFAULT_MODEL}...")
    embedded = embed_chunks(chunks, batch_size=16)
    print(f"Embedded {len(embedded)} chunk(s).")

    # --- Step 4: persist vectors + text + metadata in ChromaDB ---
    store = get_vector_store()
    stored_count = store.add_embedded_chunks(embedded)

    print(f"\nChromaDB path: {DEFAULT_PERSIST_DIR}")
    print(f"Stored (upserted): {stored_count} chunk(s)")
    print(f"Collection size: {store.count()} chunk(s)")

    # --- Step 5: semantic search — embed the query and find nearest chunks ---
    print(f"\nSearch query: {SEARCH_QUERY!r}\n")
    hits = store.search_text(SEARCH_QUERY, n_results=TOP_K, dataset_id=SAMPLE_DATASET)

    if not hits:
        print("No results returned.")
        return

    print(f"Top {len(hits)} result(s):\n")

    for rank, hit in enumerate(hits, start=1):
        print_search_hit(rank, hit)


if __name__ == "__main__":
    main()
