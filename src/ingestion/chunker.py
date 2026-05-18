"""
Text chunker for document retrieval.

Splits page text into overlapping word windows so embeddings / search
can work on smaller, consistent pieces while keeping source metadata.
"""

# --- Tuning knobs (word-based, not characters) ---
CHUNK_SIZE = 500   # max words per chunk
OVERLAP = 100      # words shared with the previous chunk


def split_into_words(text: str) -> list[str]:
    """Break text into words using whitespace (simple and predictable)."""
    return text.split()


def iter_word_chunks(
    words: list[str],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[list[str]]:
    """
    Slide a window across a word list with overlap.

    Example with chunk_size=5, overlap=2:
        [0:5], then start at 3 -> [3:8], then [6:11], ...

    Step size = chunk_size - overlap (here 500 - 100 = 400 words forward).
    """
    if not words:
        return []

    chunks: list[list[str]] = []
    step = chunk_size - overlap
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunks.append(words[start:end])
        start += step

    return chunks


def make_chunk_id(
    dataset_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
) -> str:
    """
    Build a stable, human-readable id for one chunk.

    Format: {dataset_id}_{filename}_p{page}_c{index}
    Example: 135_report.pdf_p3_c0
    """
    return f"{dataset_id}_{filename}_p{page_number}_c{chunk_index}"


def chunk_page(page: dict) -> list[dict]:
    """
    Turn one parser page record into one or more chunk records.

    Expects keys: dataset_id, filename, page_number, text.
    """
    words = split_into_words(page.get("text", ""))
    word_windows = iter_word_chunks(words)

    chunks: list[dict] = []
    dataset_id = page["dataset_id"]
    filename = page["filename"]
    page_number = page["page_number"]

    for chunk_index, window in enumerate(word_windows):
        chunk_text = " ".join(window)

        chunks.append(
            {
                "chunk_id": make_chunk_id(
                    dataset_id, filename, page_number, chunk_index
                ),
                "chunk_index": chunk_index,
                "dataset_id": dataset_id,
                "filename": filename,
                "page_number": page_number,
                "word_count": len(window),
                "text": chunk_text,
            }
        )

    return chunks


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Chunk every page record from the parser.

    Args:
        pages: Output of parse_pdfs() — one dict per PDF page.

    Returns:
        Flat list of chunk dicts ready for embedding or a vector store.
    """
    all_chunks: list[dict] = []

    for page in pages:
        # extend() merges chunks from each page into one retrieval-ready list
        all_chunks.extend(chunk_page(page))

    return all_chunks


if __name__ == "__main__":
    # Demo: chunk a single dataset so the script finishes quickly
    from src.ingestion.parser import DEFAULT_PDF_DIR, parse_pdfs

    sample_dir = DEFAULT_PDF_DIR / "135"
    pages = parse_pdfs(sample_dir)
    chunks = chunk_pages(pages)

    print(f"Pages: {len(pages)}  ->  Chunks: {len(chunks)}")

    for record in chunks[:3]:
        preview = record["text"][:80].replace("\n", " ")
        print(
            f"  {record['chunk_id']} ({record['word_count']} words): {preview!r}..."
        )
