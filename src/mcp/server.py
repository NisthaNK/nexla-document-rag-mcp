"""
FastMCP server for the document RAG pipeline.

Exposes query_documents so MCP clients (e.g. Cursor) can ask questions
and receive grounded answers with source citations.
"""

from __future__ import annotations

from fastmcp import FastMCP

from src.llm.generator import INSUFFICIENT_INFO_REPLY, GeneratedAnswer, get_generator
from src.retrieval.retriever import DEFAULT_TOP_K, get_retriever
from src.retrieval.vector_store import get_vector_store

# MCP server identity shown to clients
mcp = FastMCP(
    name="Nexla Document RAG",
    instructions=(
        "Query indexed PDF documents with semantic search and grounded answers. "
        "Use query_documents for questions about the corpus."
    ),
)


def _format_response(generated: GeneratedAnswer, chunks_retrieved: int) -> dict:
    """Turn generator output into a JSON-friendly dict for the MCP tool."""
    return {
        "question": generated.question,
        "answer": generated.answer,
        "model": generated.model,
        "chunks_retrieved": chunks_retrieved,
        "sources": [
            {
                "label": source.label,
                "chunk_id": source.chunk_id,
                "dataset_id": source.dataset_id,
                "filename": source.filename,
                "page_number": source.page_number,
            }
            for source in generated.sources
        ],
    }


def run_rag_query(
    question: str,
    dataset_id: str | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """
    Run the full RAG pipeline (retrieve → generate).

    Reuses existing Retriever and RAGGenerator without modifying them.
    """
    question = question.strip()
    if not question:
        return {
            "question": "",
            "answer": "Please provide a non-empty question.",
            "model": None,
            "chunks_retrieved": 0,
            "sources": [],
        }

    # Step 0: ensure ChromaDB has indexed chunks
    store = get_vector_store()
    if store.count() == 0:
        return {
            "question": question,
            "answer": (
                "The vector store is empty. Index documents first "
                "(e.g. run test_vector_store.py)."
            ),
            "model": None,
            "chunks_retrieved": 0,
            "sources": [],
        }

    # Step 1: semantic retrieval — find relevant chunks in ChromaDB
    retriever = get_retriever(store=store, top_k=top_k)
    retrieval = retriever.retrieve(
        question=question,
        top_k=top_k,
        dataset_id=dataset_id,
    )

    if not retrieval.results:
        return {
            "question": question,
            "answer": INSUFFICIENT_INFO_REPLY,
            "model": None,
            "chunks_retrieved": 0,
            "sources": [],
        }

    # Step 2: grounded generation — Ollama answers using only retrieved context
    generator = get_generator()
    generated = generator.generate_from_retrieval(retrieval)

    return _format_response(generated, chunks_retrieved=len(retrieval.results))


@mcp.tool(
    name="query_documents",
    description=(
        "Ask a question over indexed PDF documents. Returns a grounded answer "
        "with source citations (dataset, file, page). Optionally filter by dataset_id."
    ),
)
def query_documents(
    question: str,
    dataset_id: str | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """
    MCP tool entry point: natural-language question → grounded answer.

    Args:
        question: User question in plain English.
        dataset_id: Optional folder id under data/data (e.g. "135").
        top_k: Number of chunks to retrieve as context (default 5).
    """
    return run_rag_query(question=question, dataset_id=dataset_id, top_k=top_k)


if __name__ == "__main__":
    # Run locally: PYTHONPATH=. python -m src.mcp.server
    # Or: fastmcp run src/mcp/server.py
    mcp.run()
