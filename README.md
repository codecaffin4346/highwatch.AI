# Highwatch AI — RAG + Google Drive

Built for the Highwatch AI trial assignment. The idea is simple — connect to Google Drive, pull in your documents, chunk and embed them, and expose a `/ask` endpoint that answers questions directly from those docs using Gemini. No hallucinations, just answers grounded in what you've uploaded — with source file citations.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Architecture

```
┌──────────────┐     ┌────────────────┐     ┌───────────────┐     ┌──────────────┐
│  Google Drive │────▶│  Connectors    │────▶│  Processing   │────▶│  Embedding   │
│  (PDF/Doc/TXT)│     │  (OAuth/SA)    │     │  (Parse/Chunk)│     │  (MiniLM-L6) │
└──────────────┘     └────────────────┘     └───────────────┘     └──────┬───────┘
                                                                          │
                     ┌────────────────┐     ┌───────────────┐           │
                     │  API Layer     │◀────│  Search Layer  │◀──────────┘
                     │  (FastAPI)     │     │  (FAISS)       │
                     └────────┬───────┘     └───────────────┘
                              │
                     ┌────────▼───────┐
                     │  AI Layer      │
                     │  (Gemini Flash)│
                     └────────────────┘
```

### Project Structure

```
highwatch-rag/
├── app/
│   ├── main.py                 # FastAPI app entry point
│   ├── config.py               # Pydantic-settings configuration
│   ├── connectors/
│   │   └── gdrive.py           # Google Drive OAuth + Service Account connector
│   ├── processing/
│   │   ├── parser.py           # PDF/DOCX/TXT text extraction
│   │   └── chunker.py          # Recursive character chunking with metadata
│   ├── embedding/
│   │   └── embedder.py         # SentenceTransformers batch embedding + caching
│   ├── search/
│   │   └── vector_store.py     # FAISS index + SQLite metadata
│   ├── ai/
│   │   └── generator.py        # Gemini-based grounded answer generation
│   └── api/
│       ├── routes.py           # All API endpoints
│       └── schemas.py          # Pydantic request/response models
├── tests/
│   ├── test_chunker.py
│   ├── test_embedder.py
│   └── test_api.py
├── data/                       # Auto-created at runtime
│   ├── documents/              # Downloaded raw files
│   ├── index/                  # Persisted FAISS index + embedding cache
│   └── db/                     # SQLite metadata database
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── sample_queries.md
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI |
| Drive | google-api-python-client |
| PDF parsing | PyMuPDF |
| DOCX parsing | python-docx |
| Embeddings | all-MiniLM-L6-v2 (SentenceTransformers) |
| Vector search | FAISS (IndexFlatIP) |
| Metadata + sync state | SQLite |
| LLM | Gemini 2.0 Flash |
| Deployment | Docker |

I went with FAISS over OpenSearch to keep it dependency-free — no separate service to run. SQLite handles chunk metadata and sync state. Gemini Flash is fast enough for this use case and has a generous free tier.

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Google Cloud project with **Drive API** enabled
- Gemini API key ([get one here](https://aistudio.google.com/apikey))

### 2. Google Cloud Setup

#### Option A: Service Account (Recommended for headless operation)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or select existing)
3. Enable **Google Drive API**: `APIs & Services` → `Enable APIs` → Search "Google Drive API" → Enable
4. Create a Service Account: `IAM & Admin` → `Service Accounts` → `Create`
5. Download the JSON key file → save as `credentials.json` in the project root
6. **Share your Google Drive folder** with the service account email address

#### Option B: OAuth2 (for interactive/desktop use)

1. Same steps 1-3 as above
2. Create OAuth2 credentials: `APIs & Services` → `Credentials` → `Create Credentials` → `OAuth client ID`
3. Download the client secret JSON → save as `credentials.json`
4. Set `DRIVE_AUTH_MODE=oauth` in your `.env`

### 3. Installation

```bash
# Clone the repository
git clone https://github.com/your-username/highwatch-rag.git
cd highwatch-rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your credentials and API key
```

### 4. Run the Server

```bash
# Development mode with auto-reload
uvicorn app.main:app --reload --port 8000

# Production mode
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 5. Docker (Alternative)

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or with plain Docker
docker build -t highwatch-rag .
docker run -p 8000:8000 --env-file .env -v ./data:/app/data highwatch-rag
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/sync-drive` | POST | Sync documents from Google Drive |
| `/ask` | POST | Ask a question (RAG query) |
| `/documents` | GET | List all synced documents |
| `/documents/{doc_id}` | GET | Get document details + chunks |
| `/documents/{doc_id}` | DELETE | Delete a document from the knowledge base |
| `/reset` | POST | Wipe the entire index (for a fresh start) |
| `/health` | GET | Health check + index stats |
| `/docs` | GET | Swagger UI (auto-generated) |
| `/redoc` | GET | ReDoc (auto-generated) |

### Sync Documents

```bash
# Sync all accessible files
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{}'

# Sync a specific folder
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{"folder_id": "YOUR_FOLDER_ID"}'
```

**Response:**
```json
{
  "status": "completed",
  "documents_synced": 3,
  "documents_skipped": 0,
  "total_chunks": 47,
  "documents": [
    {"file_name": "company_policy.pdf", "chunks_created": 18, "text_length": 12450}
  ]
}
```

### Ask Questions

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is our company refund policy?",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "answer": "According to the company policy, refunds are processed within 14 business days...",
  "sources": ["company_policy.pdf"],
  "confidence": 0.9,
  "chunks_used": 3
}
```

### Ask with Metadata Filtering

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the leave policy?",
    "top_k": 3,
    "filter_files": ["company_policy.pdf"]
  }'
```

---

## What's Inside

The sync pipeline handles OAuth2 and service account auth, downloads files from Drive, and tracks what's already been processed using SQLite — so if you re-sync, it only touches files that actually changed (checked via `modifiedTime`).

Text extraction uses PyMuPDF for PDFs, python-docx for Word files, and handles encoding detection for plain text. Chunking is recursive — it tries to split on paragraphs first, then sentences, then words, so chunks stay semantically coherent rather than just cutting at a fixed character count. Each chunk carries metadata (doc_id, filename, source) for filtering later.

Embeddings are generated with `all-MiniLM-L6-v2` (384-dim). Results are cached to disk so re-syncing the same document doesn't recompute embeddings unnecessarily.

Search uses FAISS with inner product on L2-normalized vectors, which gives cosine similarity without the overhead. A similarity threshold (default 0.3) filters out weak matches before passing context to the LLM — this matters a lot for avoiding hallucinated answers.

The LLM layer uses Gemini 2.0 Flash with a strict system prompt that forces it to only answer from the provided context and always cite sources. Responses come back as JSON with `answer`, `sources`, and `confidence` fields.


## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_APPLICATION_CREDENTIALS` | `credentials.json` | Path to Google credentials |
| `DRIVE_AUTH_MODE` | `service_account` | `service_account` or `oauth` |
| `DRIVE_FOLDER_ID` | (empty) | Default Drive folder to sync |
| `GEMINI_API_KEY` | (required) | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model identifier |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `CHUNK_SIZE` | `2000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `5` | Default search results |
| `SIMILARITY_THRESHOLD` | `0.3` | Min cosine similarity score |

---

## Testing

```bash
# Install test dependencies and run all tests from project root
pytest tests/ -v

# Run specific test file
pytest tests/test_chunker.py -v   # No external deps — fast
pytest tests/test_embedder.py -v  # Downloads model on first run
pytest tests/test_api.py -v       # Requires full app init

# Via Makefile
make test
make test-chunker
```

> **Note:** A `conftest.py` in the project root ensures `app` is importable when running `pytest`
> from the project root directory without any `PYTHONPATH` manipulation.

---

## How It Works

Calling `POST /sync-drive` kicks off the pipeline. It authenticates with Google Drive, lists files matching supported MIME types (PDF, Google Docs, plain text, DOCX), and downloads them locally. Google Docs get exported as plain text via the export API. Each file's `modifiedTime` is stored in SQLite — on the next sync, anything that hasn't changed gets skipped entirely.

Once downloaded, files go through text extraction (PyMuPDF for PDFs, python-docx for Word) and then chunking. The chunker works recursively — double newlines first, then single newlines, then sentence boundaries, falling back to word splits if needed. Each chunk ends up around 2000 chars with 200-char overlap so context carries across boundaries.

Embeddings are generated in batches with `all-MiniLM-L6-v2`. The vectors get L2-normalized before being added to a FAISS `IndexFlatIP` index, which turns dot product into cosine similarity. The index and chunk metadata are both persisted to disk, so restarting the server doesn't lose anything.

On `POST /ask`, the query gets embedded the same way, FAISS returns the top-k closest chunks, and anything below the similarity threshold (0.3 by default) gets dropped before hitting the LLM. The remaining chunks are passed as context to Gemini Flash with a system prompt that tells it to only answer from what's provided and always name the source file. The response comes back as structured JSON.

---

## License

MIT — see [LICENSE](LICENSE).
