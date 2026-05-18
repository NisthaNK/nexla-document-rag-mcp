"""
Test script: parse PDFs -> chunk -> embed -> compare similarity.

Run from the project root:
    PYTHONPATH=. python test_embedd.py

The first run may download the all-MiniLM-L6-v2 model from Hugging Face.
"""

import math

from src.ingestion.chunker import chunk_pages
from src.ingestion.parser import DEFAULT_PDF_DIR, parse_pdfs
from src.retrieval.embeddings import (
    DEFAULT_MODEL,
    embed_chunks,
    embedding_dimension,
)

# Use one dataset for a quick test; set to None to process all of data/data
SAMPLE_DATASET = "135"

# How many chunk pairs to compare (see main() for which pairs are used)
SIMILARITY_PAIRS = [
    (0, 1),   # nearby chunks (often similar if overlap exists)
    (0, 2),   # a bit farther apart on the same document
    (0, -1),  # first vs last chunk (usually less similar)
]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Measure how alike two embedding vectors are.

    Returns a value near 1.0 when texts are semantically similar,
    and lower values when they are unrelated.
    """
    # Dot product: sum of element-wise products
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))

    # Vector lengths (L2 norm)
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def chunk_label(chunk: dict) -> str:
    """Short label for printing comparisons."""
    return (
        f"{chunk['chunk_id']} "
        f"(page {chunk['page_number']}, {chunk['word_count']} words)"
    )


def main() -> None:
    # --- Step 1: parse PDFs into pages ---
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

    # --- Step 2: chunk pages for retrieval ---
    chunks = chunk_pages(pages)

    if not chunks:
        print("No chunks created.")
        return

    print(f"Chunks created: {len(chunks)}")

    # --- Step 3: generate embeddings (vectors) for each chunk ---
    print(f"\nLoading model and embedding chunks ({DEFAULT_MODEL})...")
    embedded = embed_chunks(chunks, batch_size=16)

    # --- Step 4: report embedding size ---
    dim = embedding_dimension()
    print(f"\nEmbedding dimension: {dim}")
    print(f"Each chunk vector has {len(embedded[0]['embedding'])} numbers.")

    # --- Step 5: compare semantic similarity between selected chunks ---
    print("\nSemantic similarity (cosine, higher = more alike):\n")

    for i, j in SIMILARITY_PAIRS:
        # Python allows negative indices: -1 means last chunk
        chunk_a = embedded[i]
        chunk_b = embedded[j]

        score = cosine_similarity(chunk_a["embedding"], chunk_b["embedding"])

        print(f"  {score:.4f}  between:")
        print(f"    A: {chunk_label(chunk_a)}")
        print(f"    B: {chunk_label(chunk_b)}")
        print()


if __name__ == "__main__":
    main()
