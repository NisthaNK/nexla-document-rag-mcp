"""
LLM answer generator for a RAG pipeline.

Uses Ollama locally (llama3.2) to produce grounded answers from retrieved
chunks only, with explicit source citations and strict anti-hallucination instructions.

No OpenAI dependency — runs against a local Ollama server instead.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

from src.retrieval.retriever import RetrievedChunk, RetrievalResult

# Optional .env overrides (e.g. OLLAMA_BASE_URL=http://localhost:11434)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

# Local model served by Ollama — pull once with: ollama pull llama3.2
DEFAULT_MODEL = "llama3.2"

# Default Ollama HTTP endpoint (Ollama app listens here when running)
DEFAULT_OLLAMA_URL = "http://localhost:11434"

# Low temperature = stick closer to the provided context
DEFAULT_TEMPERATURE = 0.0


@dataclass
class SourceAttribution:
    """One cited source used in the generated answer."""

    label: str  # e.g. "[1]"
    chunk_id: str
    dataset_id: str
    filename: str
    page_number: int


@dataclass
class GeneratedAnswer:
    """Structured output from the RAG generator."""

    question: str
    answer: str
    sources: list[SourceAttribution]
    model: str

    def to_dict(self) -> dict:
        return asdict(self)


def get_ollama_base_url() -> str:
    """
    Return the Ollama server URL.

    Set OLLAMA_BASE_URL in .env if Ollama runs on another host/port.
    """
    load_dotenv(ENV_PATH)
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def chat_with_ollama(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str | None = None,
) -> str:
    """
    Send a chat request to the local Ollama HTTP API.

    Ollama exposes a simple REST API at /api/chat (no API key required).
    """
    url = f"{base_url or get_ollama_base_url()}/api/chat"

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }

    # httpx talks to your local Ollama process (must be running: `ollama serve`)
    with httpx.Client(timeout=120.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

    # Ollama returns the assistant reply under message.content
    return str(data.get("message", {}).get("content", ""))


def _build_sources(chunks: list[RetrievedChunk]) -> list[SourceAttribution]:
    """Assign [1], [2], ... labels that match the context blocks shown to the model."""
    sources: list[SourceAttribution] = []

    for index, chunk in enumerate(chunks, start=1):
        sources.append(
            SourceAttribution(
                label=f"[{index}]",
                chunk_id=chunk.chunk_id,
                dataset_id=chunk.dataset_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
            )
        )

    return sources


def format_context(chunks: list[RetrievedChunk]) -> str:
    """
    Turn retrieved chunks into numbered context blocks for the prompt.

    Each block includes source metadata so the model can cite [1], [2], etc.
    """
    if not chunks:
        return "(No context provided.)"

    blocks: list[str] = []

    for index, chunk in enumerate(chunks, start=1):
        header = (
            f"[{index}] "
            f"dataset_id={chunk.dataset_id}, "
            f"filename={chunk.filename}, "
            f"page={chunk.page_number}, "
            f"chunk_id={chunk.chunk_id}"
        )
        blocks.append(f"{header}\n{chunk.text}")

    return "\n\n---\n\n".join(blocks)


# Exact phrase used only when context truly cannot answer the question
INSUFFICIENT_INFO_REPLY = (
    "I don't have enough information in the provided documents to answer that question."
)


def build_system_prompt() -> str:
    """
    System instructions that keep answers grounded in retrieved text.

    Split into clear sections so the model knows when to answer vs. when to refuse.
    """
    return f"""You are a document-grounded question-answering assistant.

WHEN THE CONTEXT IS ENOUGH (most cases):
- Answer the question using ONLY facts from the provided context blocks.
- Do NOT use outside knowledge, assumptions, or guesses.
- Cite every factual claim with source labels like [1] or [2].
- Be concise and directly address the question.
- If the context answers the question, give the answer — do NOT add disclaimers.

WHEN THE CONTEXT IS NOT ENOUGH (rare):
- Reply with exactly this sentence and nothing else:
  "{INSUFFICIENT_INFO_REPLY}"
- Use that reply ONLY when the context cannot support any meaningful answer.
- Do NOT use it for partial answers — see below.

PARTIAL ANSWERS:
- If the context answers part of the question, answer that part with citations.
- You may briefly note what the context does not cover.
- Do NOT use the insufficient-information sentence if you already gave a useful answer.

CONFLICTS:
- If two sources disagree, explain the conflict and cite both.

NEVER:
- Invent facts not in the context.
- Answer the question AND also say you lack information — that is contradictory.
- Append the insufficient-information sentence after a successful answer."""


def build_user_prompt(question: str, context: str) -> str:
    """Combine the user question with numbered context blocks."""
    return f"""Question:
{question}

Context blocks (your only source of facts):
{context}

Write a grounded answer with inline citations like [1], [2].

If the context above supports an answer, provide it — without saying you lack information.
Use the insufficient-information reply only when the context cannot answer at all."""


class RAGGenerator:
    """
    Generate answers from a question plus retrieved chunks.

    Example:
        generator = RAGGenerator()
        result = generator.generate(question, retrieval_result.results)
    """

    def __init__(
        self,
        model: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        base_url: str | None = None,
    ) -> None:
        # Changed from OpenAI client → local Ollama URL + model name
        self.base_url = base_url or get_ollama_base_url()
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
        self.temperature = temperature

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GeneratedAnswer:
        """
        Produce a grounded answer from retrieved chunks.

        Args:
            question: The user's natural-language question.
            chunks: Ranked chunks from Retriever.retrieve().
        """
        question = question.strip()
        sources = _build_sources(chunks)
        context = format_context(chunks)

        # No chunks → skip the LLM call and return a safe, honest message
        if not chunks:
            return GeneratedAnswer(
                question=question,
                answer=INSUFFICIENT_INFO_REPLY,
                sources=[],
                model=self.model,
            )

        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_prompt(question, context)},
        ]

        # Call local Ollama instead of OpenAI
        answer_text = chat_with_ollama(
            messages=messages,
            model=self.model,
            temperature=self.temperature,
            base_url=self.base_url,
        )

        return GeneratedAnswer(
            question=question,
            answer=answer_text.strip(),
            sources=sources,
            model=self.model,
        )

    def generate_from_retrieval(self, retrieval: RetrievalResult) -> GeneratedAnswer:
        """Convenience wrapper when you already have a RetrievalResult object."""
        return self.generate(question=retrieval.question, chunks=retrieval.results)


def get_generator() -> RAGGenerator:
    """Factory helper for scripts and tests."""
    return RAGGenerator()


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
) -> GeneratedAnswer:
    """One-shot helper — generate without creating a RAGGenerator instance."""
    return get_generator().generate(question=question, chunks=chunks)


if __name__ == "__main__":
    # Demo: retrieve context, then generate an answer with local Ollama
    from src.retrieval.retriever import get_retriever

    demo_question = "Who pays for repatriation of immigration detainees remains?"
    demo_dataset = "135"

    retrieval = get_retriever().retrieve(
        question=demo_question,
        top_k=3,
        dataset_id=demo_dataset,
    )

    result = get_generator().generate_from_retrieval(retrieval)

    print(f"Question: {result.question}\n")
    print(f"Answer ({result.model} via Ollama):\n{result.answer}\n")
    print("Sources:")
    for source in result.sources:
        print(
            f"  {source.label}  dataset={source.dataset_id}  "
            f"{source.filename} p.{source.page_number}  ({source.chunk_id})"
        )
