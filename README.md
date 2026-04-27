# Highwatch AI — RAG + Google Drive System

> **Your personal ChatGPT over Google Drive.** Connect to Google Drive, fetch documents, process them into intelligent chunks, generate embeddings, and answer questions grounded in your documents — with source citations.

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

| Layer | Technology | Why |
|-------|-----------|-----|
| **API** | FastAPI | Async, auto-docs, Pydantic validation |
| **Drive** | google-api-python-client | Official Google SDK |
| **PDF** | PyMuPDF (fitz) | Fastest, highest quality extraction |
| **DOCX** | python-docx | Reliable Word doc parsing |
| **Embeddings** | all-MiniLM-L6-v2 | 384-dim, fast, high accuracy |
| **Vector Store** | FAISS (IndexFlatIP) | Efficient, no infrastructure needed |
| **Metadata** | SQLite | Zero-config, file-based persistence |
| **LLM** | Gemini 2.0 Flash | Free tier, fast, strong quality |
| **Container** | Docker | Reproducible deployment |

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

## Key Features

### ✅ Must-Have (Implemented)
- **Google Drive Integration** — OAuth2 and Service Account support
- **Document Processing** — PDF, DOCX, and TXT extraction with text normalization
- **End-to-End RAG** — Embed → Search → Generate with source citations

### 🚀 Strong Candidate (Implemented)
- **Smart Chunking** — Recursive character splitting (paragraph → sentence → word) with overlap
- **Relevant Answers** — Grounded in documents with confidence scoring
- **Clean API Design** — Pydantic schemas, auto-generated OpenAPI docs

### 🏆 Exceptional (Implemented)
- **Incremental Sync** — Tracks `modifiedTime`, only re-processes changed documents
- **Embedding Cache** — File + memory cache avoids re-computation on re-sync
- **Metadata Filtering** — Filter search by filename, doc_id
- **Async Pipeline** — FastAPI async endpoints with background task support
- **Similarity Threshold** — Rejects low-confidence results to prevent hallucination

---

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

1. **Sync** (`POST /sync-drive`)
   - Connects to Google Drive via OAuth2 or Service Account
   - Lists files with pagination, filtering supported MIME types
   - Downloads PDFs/exports Google Docs as plain text
   - Tracks sync state in SQLite for incremental updates

2. **Process**
   - Extracts text using PyMuPDF (PDF), python-docx (DOCX), or direct read (TXT)
   - Cleans and normalizes text (encoding fixes, whitespace normalization)
   - Splits into chunks using recursive character splitting with smart separators
   - Attaches metadata: `doc_id`, `file_name`, `source`, `chunk_index`

3. **Embed**
   - Generates 384-dimensional embeddings via `all-MiniLM-L6-v2`
   - Batch processing for efficiency
   - File-based caching to avoid re-computation

4. **Store**
   - Adds L2-normalized vectors to FAISS `IndexFlatIP` (cosine similarity)
   - Stores chunk metadata in SQLite for filtering and retrieval
   - Persists index to disk for restart recovery

5. **Query** (`POST /ask`)
   - Embeds the user's question
   - Retrieves top-k similar chunks from FAISS
   - Applies optional metadata filters (filename, doc_id)
   - Filters by similarity threshold (default 0.3)
   - Passes context + question to Gemini Flash
   - Returns grounded answer with source citations

---

## License

MIT License — see [LICENSE](LICENSE) for details.
