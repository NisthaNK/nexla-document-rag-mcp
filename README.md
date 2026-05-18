# Nexla Document RAG (MCP)

A **Model Context Protocol (MCP)** server that answers questions over a local PDF corpus using **Retrieval-Augmented Generation (RAG)**. Documents are parsed, chunked, embedded, and stored in **ChromaDB**; answers are generated locally with **Ollama (`llama3.2`)** and include **source citations**.

Built as a modular Python pipeline you can run step-by-step or expose to MCP clients such as **Cursor**.

---

## Project overview

This system lets you:

1. **Ingest** PDFs from `data/data/<dataset_id>/` (recursive scan)
2. **Parse** text page-by-page with **PyMuPDF**
3. **Chunk** pages into overlapping word windows for retrieval
4. **Embed** chunks with **sentence-transformers** (`all-MiniLM-L6-v2`)
5. **Store** vectors in a persistent **ChromaDB** index
6. **Retrieve** semantically similar chunks for a user question
7. **Generate** grounded answers with **Ollama**, citing dataset, file, and page
8. **Expose** the flow via **FastMCP** as the `query_documents` tool

The design favors **clarity and composability**: each stage is a small module with matching `test_*.py` scripts so you can validate one layer at a time.

---

## Architecture

```mermaid
flowchart LR
    subgraph ingestion [Ingestion]
        PDFs[data/data PDFs]
        Parser[parser.py PyMuPDF]
        Chunker[chunker.py overlap chunks]
        PDFs --> Parser --> Chunker
    end

    subgraph retrieval [Retrieval]
        Embed[embeddings.py]
        Chroma[(ChromaDB)]
        Retriever[retriever.py]
        Chunker --> Embed --> Chroma
        Chroma --> Retriever
    end

    subgraph generation [Generation]
        Ollama[Ollama llama3.2]
        Generator[generator.py]
        Retriever --> Generator --> Ollama
    end

    subgraph mcp [MCP]
        Server[server.py FastMCP]
        Client[MCP Client e.g. Cursor]
        Generator --> Server
        Client -->|query_documents| Server
    end
```

**End-to-end flow**

| Step | Module | Output |
|------|--------|--------|
| 1 | `parser.py` | Page records with `dataset_id`, `filename`, `page_number`, `text` |
| 2 | `chunker.py` | Chunk records with stable `chunk_id` |
| 3 | `embeddings.py` | Chunk vectors (384-dim) |
| 4 | `vector_store.py` | Persisted index under `data/chroma_db/` |
| 5 | `retriever.py` | Top-k ranked chunks for a question |
| 6 | `generator.py` | Grounded answer + source list |
| 7 | `server.py` | MCP tool JSON response |

---

## Folder structure

```
nexla_MCP/
├── data/
│   ├── data/                 # PDFs: data/data/<dataset_id>/*.pdf
│   └── chroma_db/            # Persistent ChromaDB (created on first index)
├── src/
│   ├── ingestion/
│   │   ├── parser.py         # Recursive PDF parsing (PyMuPDF)
│   │   └── chunker.py        # Word chunks (500 words, 100 overlap)
│   ├── retrieval/
│   │   ├── embeddings.py     # sentence-transformers embeddings
│   │   ├── vector_store.py   # ChromaDB read/write
│   │   └── retriever.py      # Semantic search
│   ├── llm/
│   │   └── generator.py      # Ollama grounded generation
│   └── mcp/
│       └── server.py         # FastMCP `query_documents` tool
├── test_parser.py            # Step tests for each pipeline stage
├── test_chunker.py
├── test_embedd.py
├── test_vector_store.py        # Full ingest → Chroma (main indexing entry)
├── test_retriever.py
├── test_generator.py           # End-to-end RAG without MCP
├── requirements.txt
├── .env                        # Optional: OLLAMA_BASE_URL, OLLAMA_MODEL
└── README.md
```

---

## Prerequisites

- **Python 3.10+** (tested on 3.13)
- **Ollama** installed and running locally
- Enough disk/RAM for embedding models and Chroma persistence

---

## Setup

### 1. Clone and create a virtual environment

```bash
cd nexla_MCP
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Pull the local LLM

```bash
ollama pull llama3.2
ollama serve   # if not already running
```

### 3. Add documents

Place PDFs under dataset folders:

```
data/data/
├── 135/
│   └── report.pdf
├── 61/
│   └── NYSE_BAC_2020.pdf
└── ...
```

The folder name (e.g. `135`) becomes `dataset_id` metadata for filtering and citations.

### 4. Optional environment variables

Create `.env` at the project root if you need overrides:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

No cloud API key is required for generation.

---

## How to run ingestion

Ingestion = **parse → chunk → embed → store in ChromaDB**.

All commands assume the project root and:

```bash
export PYTHONPATH=.
```

### Quick path (recommended)

Index one dataset (fast for testing):

```bash
# Edit SAMPLE_DATASET in test_vector_store.py, or use defaults (135)
python test_vector_store.py
```

Index the **full corpus** (slower — hundreds of PDFs):

```python
# In test_vector_store.py, set:
SAMPLE_DATASET = None
```

Then run:

```bash
python test_vector_store.py
```

### Step-by-step validation

| Script | What it tests |
|--------|----------------|
| `python test_parser.py` | PDF parsing only |
| `python test_chunker.py` | Parsing + chunking |
| `python test_embedd.py` | Parsing + chunking + embeddings |
| `python test_vector_store.py` | Full index into ChromaDB |

Chroma data persists in `data/chroma_db/`. Re-running ingestion **upserts** chunks by `chunk_id`.

---

## How to run retrieval

Retrieval assumes ChromaDB is already populated.

### Semantic search only

```bash
python test_retriever.py
```

### Full RAG (retrieve + Ollama answer)

```bash
python test_generator.py
```

### Programmatic usage

```python
from src.retrieval.retriever import get_retriever
from src.llm.generator import get_generator

retrieval = get_retriever().retrieve(
    "Who pays for repatriation of detainees remains?",
    top_k=5,
    dataset_id="135",
)

answer = get_generator().generate_from_retrieval(retrieval)
print(answer.answer)
for src in answer.sources:
    print(src.label, src.filename, src.page_number)
```

---

## How to run the MCP server

### Start the server

```bash
source venv/bin/activate
export PYTHONPATH=.

python -m src.mcp.server
# or: fastmcp run src/mcp/server.py
```

### Tool: `query_documents`

| Argument | Required | Description |
|----------|----------|-------------|
| `question` | Yes | Natural-language question |
| `dataset_id` | No | Limit search to one dataset folder |
| `top_k` | No | Number of chunks for context (default: 5) |

**Example response**

```json
{
  "question": "Who pays for repatriation of remains?",
  "answer": "According to the report [1], ...",
  "model": "llama3.2",
  "chunks_retrieved": 5,
  "sources": [
    {
      "label": "[1]",
      "chunk_id": "135_report.pdf_p4_c0",
      "dataset_id": "135",
      "filename": "report.pdf",
      "page_number": 4
    }
  ]
}
```

### Cursor MCP configuration

Add to your MCP settings (adjust `cwd` to your machine):

```json
{
  "mcpServers": {
    "nexla-rag": {
      "command": "python",
      "args": ["-m", "src.mcp.server"],
      "cwd": "/path/to/nexla_MCP",
      "env": { "PYTHONPATH": "." }
    }
  }
}
```

**Prerequisites before querying:** run ingestion (`test_vector_store.py`) and ensure Ollama is running.

---

## Example queries

Try these after indexing dataset `135` (or your own corpus):

| Question | Good for testing |
|----------|------------------|
| Who is responsible for the cost of repatriating detainees remains? | Policy / legal content |
| What countries are covered in the comparative summary? | Multi-country lists |
| What does the report say about burial financial assistance? | Specific program details |
| Summarize obligations when a detainee dies in custody | Synthesis across chunks |

With MCP:

```
Use query_documents with question "Who pays for repatriation costs?" and dataset_id "135"
```

---

## Technical decisions

| Decision | Rationale |
|----------|-----------|
| **PyMuPDF** | Fast, reliable text extraction for native PDFs; simple Python API |
| **Word-based chunking (500 / 100 overlap)** | Keeps chunks near embedding model context habits; overlap reduces boundary cuts |
| **all-MiniLM-L6-v2** | Lightweight, 384-dim embeddings; strong baseline for semantic search |
| **ChromaDB (local persistent)** | Simple vector store with metadata filters; no separate DB server |
| **Cosine distance in Chroma** | Aligns with sentence-transformer similarity geometry |
| **Ollama + llama3.2** | Local, private generation; no paid API dependency |
| **temperature = 0** | Reduces creative hallucination; favors faithful paraphrase |
| **Strict grounded prompts** | System rules require citations; refuse only when context is truly insufficient |
| **FastMCP** | Standard MCP exposure for IDE agents with minimal boilerplate |
| **Per-page chunking** | Preserves accurate `page_number` in metadata and citations |
| **Modular `test_*.py` scripts** | Each layer debuggable in isolation — friendly for learning and iteration |

---

## Limitations

- **Text-only PDFs**: Scanned/image PDFs without OCR may yield empty or poor text.
- **Whitespace tokenization**: Chunking uses `str.split()` — not linguistic sentence boundaries.
- **No cross-page chunking**: Very long ideas split at page boundaries (mitigated somewhat by overlap within a page).
- **Single embedding model**: No re-ranking or hybrid sparse+dense retrieval.
- **Local compute**: Full-corpus embedding and Ollama generation can be slow on large collections.
- **English-oriented stack**: Model and prompts assume English documents and queries.
- **MCP server loads models on demand**: First query after startup may be slower (embedding model + Ollama).
- **No authentication on MCP server**: Intended for local development, not public deployment as-is.

---

## Vibe coding reflection

This project was built **iteratively with AI-assisted development** (“vibe coding”): start with a working parser, add a test script, then layer chunking, embeddings, storage, retrieval, generation, and finally MCP — without rewriting earlier pieces.

What worked well:

- **Small modules + matching tests** made it easy to see failures at the right layer.
- **Stable metadata** (`dataset_id`, `chunk_id`, page numbers) early on paid off for citations and MCP responses.
- **Swapping OpenAI for Ollama** was isolated to `generator.py`, proving the value of a thin retrieval/generation split.

What we learned:

- Prompt wording matters: an overly aggressive “I don’t have enough information” rule caused contradictory answers until the prompt was split into clear “answer vs. refuse” sections.
- **Indexing once, querying many times** is the right mental model — treat Chroma as your search index, not a throwaway cache.

---

## Future improvements

- [ ] **OCR pipeline** for scanned PDFs (e.g. Tesseract or dedicated PDF OCR)
- [ ] **Ingestion CLI** — single command to parse, chunk, embed, and index a path
- [ ] **Cross-page chunking** with metadata for page ranges
- [ ] **Re-ranker** (e.g. cross-encoder) on top of vector retrieval
- [ ] **Evaluation harness** — golden Q&A pairs per dataset with recall@k metrics
- [ ] **Streaming answers** from Ollama for MCP clients
- [ ] **Incremental ingest** — detect new/changed PDFs without full re-index
- [ ] **Docker Compose** — Ollama + app + optional Chroma service
- [ ] **Auth and rate limits** if exposing MCP beyond localhost
- [ ] **Multi-collection Chroma** — separate indexes per project or tenant

---

## License

Add your license here (e.g. MIT) if you plan to open-source or share the repository.

---

## Quick reference

```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2

# Index documents
export PYTHONPATH=.
python test_vector_store.py

# Query locally
python test_generator.py

# MCP server
python -m src.mcp.server
```
