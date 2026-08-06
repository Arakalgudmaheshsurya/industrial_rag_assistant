# Industrial Document RAG Assistant

A retrieval-augmented generation (RAG) service for industrial documentation — manuals, datasheets, and maintenance guides. Ask a question, get an answer grounded in your own documents, with source citations for every chunk used.

Built as a FastAPI microservice: ingest PDFs or text files once, then query them through a simple REST API.

## How it works

```
data/docs/*.pdf|*.txt
        │
        ▼
   Ingestion (pypdf → chunking)
        │
        ▼
   sentence-transformers embeddings
        │
        ▼
   FAISS vector index  ──►  storage/
        │
        ▼  (at query time)
   Top-k semantic retrieval
        │
        ▼
   OpenAI LLM answer synthesis
   (grounded in retrieved chunks, with sources)
```

1. **Ingest** — `app/ingest.py` reads every PDF/TXT in `data/docs/`, splits it into overlapping chunks, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and writes a FAISS index plus a chunk store to `storage/`.
2. **Retrieve** — at query time, the question is embedded and the FAISS index returns the top-k most similar chunks with normalized similarity scores.
3. **Generate** — retrieved chunks (with source filename and chunk id) are passed as context to an OpenAI model, which synthesizes a grounded answer. Without an API key, the service still returns the retrieved context so retrieval can be tested standalone.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure (optional — defaults work for retrieval-only mode)
cat > .env << 'ENV'
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=4
ENV

# 3. Drop documents into data/docs/ then build the index
python -m app.ingest

# 4. Run the API
uvicorn app.main:app --reload
```

## API

| Method | Route  | Description |
|--------|--------|-------------|
| GET    | `/`    | Health check |
| POST   | `/ask` | Ask a question: `{"question": "...", "top_k": 4}` → grounded answer + cited source chunks |

Example:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the recommended maintenance interval?", "top_k": 4}'
```

## Configuration

All settings load from `.env` via `python-dotenv` (see `app/config.py`):

| Variable          | Default                                  | Purpose |
|-------------------|------------------------------------------|---------|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for chunks and queries |
| `OPENAI_API_KEY`  | *(empty)*                                | Enables LLM answer synthesis; retrieval works without it |
| `OPENAI_MODEL`    | `gpt-4o-mini`                            | Model used for answer generation |
| `TOP_K`           | `4`                                      | Default number of chunks retrieved per query |

## Project structure

```
app/
  main.py      # FastAPI app and routes
  rag.py       # RAGPipeline: retrieval + grounded answer generation
  ingest.py    # Document reading, chunking, embedding, FAISS index build
  config.py    # Environment-driven configuration
  schemas.py   # Pydantic request models
  utils.py     # Text chunking helpers
data/docs/     # Your source documents (PDF/TXT)
storage/       # Generated chunk store and FAISS index
```

## Tech stack

Python · FastAPI · FAISS · sentence-transformers · OpenAI · pypdf · Pydantic · Uvicorn
