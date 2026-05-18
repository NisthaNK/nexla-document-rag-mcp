"""
Embedding generator for document retrieval.

Uses sentence-transformers to turn chunk text into dense vectors
while keeping all chunk metadata attached.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

# Small, fast model — good default for semantic search
DEFAULT_MODEL = "all-MiniLM-L6-v2"

# Loaded once and reused (downloading the model happens on first use)
_model: SentenceTransformer | None = None


def get_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """
    Return a shared SentenceTransformer instance.

    Loading the model is slow, so we cache it in _model instead of
    creating a new one on every embed call.
    """
    global _model

    if _model is None:
        _model = SentenceTransformer(model_name)

    return _model


def embed_text(text: str, model_name: str = DEFAULT_MODEL) -> list[float]:
    """
    Embed a single string.

    Returns a plain Python list of floats (easy to store as JSON or in a DB).
    """
    model = get_model(model_name)

    # encode() returns a 1-D numpy array for one sentence
    vector = model.encode(text, convert_to_numpy=True)
    return vector.tolist()


def embed_texts(
    texts: list[str],
    batch_size: int = 32,
    model_name: str = DEFAULT_MODEL,
) -> list[list[float]]:
    """
    Embed many strings in batches (much faster than one-by-one).

    batch_size controls how many texts are sent to the model at once.
    """
    if not texts:
        return []

    model = get_model(model_name)

    # encode() on a list returns a 2-D array: (num_texts, embedding_dim)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    # Convert each row to a Python list for downstream storage
    return [vector.tolist() for vector in vectors]


def embed_chunks(
    chunks: list[dict],
    batch_size: int = 32,
    model_name: str = DEFAULT_MODEL,
) -> list[dict]:
    """
    Attach an embedding vector to each chunk dict from the chunker.

    Input chunk keys (preserved): chunk_id, dataset_id, filename,
    page_number, chunk_index, word_count, text.

    Adds:
        embedding — list of floats from the model
    """
    if not chunks:
        return []

    # Pull all texts in order so vectors line up with chunks
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts, batch_size=batch_size, model_name=model_name)

    embedded: list[dict] = []

    for chunk, vector in zip(chunks, vectors, strict=True):
        # Copy metadata and add the vector (do not drop any chunk fields)
        record = {**chunk, "embedding": vector}
        embedded.append(record)

    return embedded


def embedding_dimension(model_name: str = DEFAULT_MODEL) -> int:
    """Return vector size for the model (384 for all-MiniLM-L6-v2)."""
    model = get_model(model_name)
    return int(model.get_embedding_dimension())


if __name__ == "__main__":
    # Quick demo with two short strings
    samples = [
        "Repatriation of immigration detainees.",
        "Machine learning for document search.",
    ]

    vectors = embed_texts(samples)
    dim = embedding_dimension()

    print(f"Model: {DEFAULT_MODEL}")
    print(f"Embedding dimension: {dim}")
    print(f"Embedded {len(vectors)} text(s).")

    for i, vec in enumerate(vectors):
        print(f"  [{i}] first 5 values: {vec[:5]}")
