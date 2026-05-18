"""
Modular PDF parser using PyMuPDF.

Recursively reads PDFs under data/data (including subfolders),
extracts text page by page, and returns structured records with metadata.
"""

from pathlib import Path

import fitz  # PyMuPDF


# Default root: project_root/data/data (each subfolder is one dataset id)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF_DIR = PROJECT_ROOT / "data" / "data"


def get_dataset_id(pdf_path: Path) -> str:
    """
    Read the dataset folder id from a PDF path.

    Always measured from data/data (DEFAULT_PDF_DIR), not from a subfolder
    you might pass into parse_pdfs().

    Layout example:
        data/data/135/report.pdf  ->  dataset id is "135"
        data/data/61/docs/a.pdf   ->  dataset id is still "61"
    """
    relative_path = pdf_path.relative_to(DEFAULT_PDF_DIR)
    # parts[0] is the top-level folder name under data/data (e.g. "135", "61")
    return relative_path.parts[0]


def get_pdf_paths(pdf_dir: Path) -> list[Path]:
    """
    Find all PDF files under pdf_dir, including every subfolder.

    Uses recursive glob (rglob): unlike glob("*.pdf"), rglob("*.pdf")
    walks the full folder tree so nested PDFs are not missed.
    """
    if not pdf_dir.is_dir():
        return []

    # rglob = "recursive glob" — searches pdf_dir and all folders below it
    return sorted(pdf_dir.rglob("*.pdf"))


def extract_pages_from_pdf(
    pdf_path: Path,
    dataset_id: str | None = None,
) -> list[dict]:
    """
    Open one PDF and build one dictionary per page.

    Each record contains dataset_id, filename, page_number (1-based), and text.
    """
    pages: list[dict] = []
    filename = pdf_path.name

    # fitz.open() loads the document; 'with' ensures it is closed after use
    with fitz.open(pdf_path) as document:
        total_pages = document.page_count

        for page_index in range(total_pages):
            page = document.load_page(page_index)

            # get_text() returns plain text for the whole page
            text = page.get_text().strip()

            pages.append(
                {
                    "dataset_id": dataset_id,
                    "filename": filename,
                    "source_path": str(pdf_path),
                    "page_number": page_index + 1,  # humans count pages from 1
                    "total_pages": total_pages,
                    "text": text,
                }
            )

    return pages


def parse_pdfs(pdf_dir: Path | str | None = None) -> list[dict]:
    """
    Recursively read all PDFs under a folder and return structured page records.

    Args:
        pdf_dir: Root folder to scan (default: data/data). PDFs may live in
                 subfolders; each top-level subfolder name is used as dataset_id.

    Returns:
        A list of dicts, one per page across all PDFs, e.g.:
        [
            {
                "dataset_id": "135",
                "filename": "report.pdf",
                "source_path": "/path/to/data/data/135/report.pdf",
                "page_number": 1,
                "total_pages": 10,
                "text": "Page content here...",
            },
            ...
        ]
    """
    folder = Path(pdf_dir) if pdf_dir is not None else DEFAULT_PDF_DIR
    all_pages: list[dict] = []

    for pdf_path in get_pdf_paths(folder):
        # Tag each page with the dataset folder that owns this PDF
        dataset_id = get_dataset_id(pdf_path)
        all_pages.extend(extract_pages_from_pdf(pdf_path, dataset_id=dataset_id))

    return all_pages


if __name__ == "__main__":
    # Quick demo when you run: python -m src.ingestion.parser
    results = parse_pdfs()
    print(f"Parsed {len(results)} page(s) from {DEFAULT_PDF_DIR}")

    for record in results[:3]:
        preview = record["text"][:80].replace("\n", " ")
        print(
            f"  [{record['dataset_id']}] {record['filename']} "
            f"p.{record['page_number']}/{record['total_pages']}: {preview!r}..."
        )
