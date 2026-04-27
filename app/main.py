"""
Highwatch AI — RAG + Google Drive System
FastAPI application entry point with lifespan management.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router, init_components

# ── Logging ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)-30s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan ────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize components on startup, cleanup on shutdown."""
    logger.info("=" * 60)
    logger.info("  Highwatch AI — RAG + Google Drive System")
    logger.info("  Starting up...")
    logger.info("=" * 60)

    # Initialize all shared components
    init_components()

    yield

    logger.info("Shutting down Highwatch AI...")


# ── App ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Highwatch AI — RAG + Google Drive",
    description=(
        "A production-quality RAG pipeline that connects to Google Drive, "
        "fetches documents (PDF/Docs/TXT), processes and chunks them, "
        "generates embeddings, stores knowledge, and answers user questions "
        "using that knowledge. Your personal ChatGPT over Google Drive."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ──────────────────────────────────────────────────────
app.include_router(router, tags=["RAG Pipeline"])


# ── Root ────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint — redirect info."""
    return {
        "service": "Highwatch AI — RAG + Google Drive",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "sync": "POST /sync-drive",
            "ask": "POST /ask",
            "documents": "GET /documents",
            "document_detail": "GET /documents/{doc_id}",
            "delete_document": "DELETE /documents/{doc_id}",
            "reset": "POST /reset",
            "health": "GET /health",
        },
    }
