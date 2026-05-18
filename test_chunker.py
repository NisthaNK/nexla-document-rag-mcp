"""
Test script for the PDF parser + text chunker pipeline.

Run from the project root:
    PYTHONPATH=. python test_chunker.py

Parses PDFs under data/data, splits page text into chunks, and prints a summary.
"""

from src.ingestion.chunker import CHUNK_SIZE, OVERLAP, chunk_pages
from src.ingestion.parser import DEFAULT_PDF_DIR, parse_pdfs

# Parse only one dataset folder for a faster test run.
# Set to None to process every PDF under data/data (slower).
SAMPLE_DATASET = "135"

# How many chunk records to print in detail
PREVIEW_LIMIT = 5

# Characters of chunk text to show per sample
TEXT_PREVIEW_LENGTH = 200


def main() -> None:
    # Step 1: parse PDFs into page records (one dict per page)
    if SAMPLE_DATASET is not None:
        pdf_root = DEFAULT_PDF_DIR / SAMPLE_DATASET
        print(f"Parsing PDFs in: {pdf_root}\n")
        pages = parse_pdfs(pdf_root)
    else:
        print(f"Parsing all PDFs under: {DEFAULT_PDF_DIR}\n")
        pages = parse_pdfs()

    if not pages:
        print("No pages extracted. Add PDFs under data/data/<dataset_id>/ and try again.")
        return

    print(f"Pages parsed: {len(pages)}")

    # Step 2: split each page into overlapping word chunks for retrieval
    chunks = chunk_pages(pages)

    if not chunks:
        print("No chunks created (pages may be empty).")
        return

    total_chunks = len(chunks)
    print(f"Total chunks: {total_chunks}")
    print(f"Chunk settings: {CHUNK_SIZE} words, {OVERLAP} word overlap\n")

    # Step 3: show a few sample chunks with metadata and word counts
    sample_chunks = chunks[:PREVIEW_LIMIT]
    print(f"Sample chunks (first {len(sample_chunks)}):\n")

    for chunk in sample_chunks:
        print(f"Chunk id:     {chunk['chunk_id']}")
        print(f"Dataset id:   {chunk['dataset_id']}")
        print(f"Filename:     {chunk['filename']}")
        print(f"Page number:  {chunk['page_number']}")
        print(f"Chunk index:  {chunk['chunk_index']}")
        print(f"Word count:   {chunk['word_count']}")

        text_preview = chunk["text"][:TEXT_PREVIEW_LENGTH]
        print(f"Text preview:\n{text_preview}")
        print("-" * 60)

    if total_chunks > PREVIEW_LIMIT:
        remaining = total_chunks - PREVIEW_LIMIT
        print(f"... and {remaining} more chunk(s) not shown.")


if __name__ == "__main__":
    main()
