"""
Test script for the recursive PDF parser.

Run from the project root:
    PYTHONPATH=. python test_parser.py

This loads every PDF under data/data (all dataset folders) and prints
a short sample of the extracted page records.
"""

from src.ingestion.parser import parse_pdfs

# How many page records to print (the rest are still parsed, just not shown)
PREVIEW_LIMIT = 5

# How many characters of page text to show per record
TEXT_PREVIEW_LENGTH = 300


def main() -> None:
    # No argument needed: parse_pdfs() defaults to data/data and scans recursively
    pages = parse_pdfs()

    if not pages:
        print("No pages extracted.")
        print("Add PDFs under data/data/<dataset_id>/ and run again.")
        return

    # One dict per page across all PDFs and datasets
    total_pages = len(pages)
    print(f"Total extracted pages: {total_pages}\n")

    # Slice [:PREVIEW_LIMIT] takes only the first few items from the list
    sample_pages = pages[:PREVIEW_LIMIT]

    print(f"Showing first {len(sample_pages)} record(s):\n")

    for page in sample_pages:
        dataset_id = page["dataset_id"]
        filename = page["filename"]
        page_number = page["page_number"]

        # Short snippet of the page body (full text stays in `page["text"]`)
        text_preview = page["text"][:TEXT_PREVIEW_LENGTH]

        print(f"Dataset id:  {dataset_id}")
        print(f"Filename:    {filename}")
        print(f"Page number: {page_number}")
        print(f"Text preview:\n{text_preview}")
        print("-" * 60)

    if total_pages > PREVIEW_LIMIT:
        remaining = total_pages - PREVIEW_LIMIT
        print(f"... and {remaining} more page(s) not shown.")


if __name__ == "__main__":
    main()
