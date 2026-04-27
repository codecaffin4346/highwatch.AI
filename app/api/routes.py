"""
API Routes — FastAPI endpoints for sync, query, and document management.
"""

import logging
from typing import List

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.api.schemas import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    ResetResponse,
    SyncRequest,
    SyncResponse,
)
from app.connectors.gdrive import GoogleDriveConnector
from app.processing.parser import extract_text
from app.processing.chunker import chunk_document
from app.embedding.embedder import Embedder
from app.search.vector_store import VectorStore
from app.ai.generator import AnswerGenerator

logger = logging.getLogger(__name__)

router = APIRouter()

# ── Shared instances (initialized lazily in main.py lifespan) ──
drive_connector: GoogleDriveConnector = None  # type: ignore
embedder: Embedder = None                      # type: ignore
vector_store: VectorStore = None               # type: ignore
answer_generator: AnswerGenerator = None       # type: ignore


def init_components():
    """Initialize all shared components. Called from main.py lifespan."""
    global drive_connector, embedder, vector_store, answer_generator

    logger.info("Initializing components...")

    drive_connector = GoogleDriveConnector()
    embedder = Embedder()
    vector_store = VectorStore(dimension=embedder.dimension)
    answer_generator = AnswerGenerator()

    logger.info("All components initialized")


# ── POST /sync-drive ────────────────────────────────────────────

@router.post(
    "/sync-drive",
    response_model=SyncResponse,
    responses={500: {"model": ErrorResponse}},
    summary="Sync documents from Google Drive",
    description="Fetches documents from Google Drive, processes them into chunks, "
                "generates embeddings, and stores them for RAG queries. "
                "Supports incremental sync — only modified documents are re-processed.",
)
async def sync_drive(request: SyncRequest, background_tasks: BackgroundTasks):
    """Sync documents from Google Drive and process them for RAG."""
    try:
        # Step 1: Sync files from Google Drive
        logger.info(f"Starting Drive sync (folder_id={request.folder_id})")
        synced, skipped, file_records = drive_connector.sync_drive(
            folder_id=request.folder_id
        )

        # Step 2: Process newly synced documents
        total_chunks = 0
        doc_details = []

        for record in file_records:
            if record.get("sync_status") != "synced":
                continue

            local_path = record.get("local_path", "")
            if not local_path:
                continue

            file_id = record["file_id"]
            file_name = record["file_name"]
            mime_type = record["mime_type"]

            try:
                # Extract text
                text = extract_text(local_path, mime_type)

                if not text.strip():
                    logger.warning(f"No text extracted from {file_name}")
                    continue

                # Remove old chunks for this document (for re-sync)
                vector_store.remove_document(file_id)

                # Chunk the document
                chunks = chunk_document(
                    text=text,
                    doc_id=file_id,
                    file_name=file_name,
                    source="gdrive",
                    extra_metadata={"mime_type": mime_type},
                )

                if not chunks:
                    continue

                # Generate embeddings
                chunk_texts = [c.text for c in chunks]
                embeddings = embedder.embed_texts(chunk_texts)

                # Store in vector store
                vector_store.add_chunks(chunks, embeddings)

                total_chunks += len(chunks)
                doc_details.append({
                    "file_name": file_name,
                    "file_id": file_id,
                    "chunks_created": len(chunks),
                    "text_length": len(text),
                })

            except Exception as e:
                logger.error(f"Error processing {file_name}: {e}")
                doc_details.append({
                    "file_name": file_name,
                    "file_id": file_id,
                    "error": str(e),
                })

        return SyncResponse(
            status="completed",
            documents_synced=synced,
            documents_skipped=skipped,
            total_chunks=total_chunks,
            documents=doc_details,
        )

    except Exception as e:
        logger.error(f"Sync error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /ask ───────────────────────────────────────────────────

@router.post(
    "/ask",
    response_model=AskResponse,
    responses={500: {"model": ErrorResponse}},
    summary="Ask a question against synced documents",
    description="Converts your question to an embedding, retrieves the most relevant "
                "document chunks, and uses AI to generate a grounded answer with source citations.",
)
async def ask_question(request: AskRequest):
    """RAG query — embed question, retrieve chunks, generate answer."""
    try:
        # Step 1: Embed the query
        query_embedding = embedder.embed_query(request.query)

        # Step 2: Search the vector store
        results = vector_store.search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            filter_files=request.filter_files,
        )

        logger.info(
            f"Query: '{request.query}' → {len(results)} chunks retrieved"
        )

        # Step 3: Generate answer via LLM
        answer_data = answer_generator.generate_answer(
            query=request.query,
            chunks=results,
        )

        return AskResponse(
            answer=answer_data["answer"],
            sources=answer_data["sources"],
            confidence=answer_data["confidence"],
            chunks_used=answer_data["chunks_used"],
        )

    except Exception as e:
        logger.error(f"Ask error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /documents ──────────────────────────────────────────────

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all synced documents",
    description="Returns metadata for all documents that have been synced from Google Drive.",
)
async def list_documents():
    """List all synced documents with chunk counts."""
    try:
        files = drive_connector.get_all_synced_files()

        docs = []
        for f in files:
            file_id = f["file_id"]
            chunks = vector_store.get_document_chunks(file_id)
            docs.append(DocumentInfo(
                file_id=file_id,
                file_name=f["file_name"],
                mime_type=f["mime_type"],
                modified_time=f["modified_time"],
                sync_status=f["sync_status"],
                synced_at=f.get("synced_at"),
                chunk_count=len(chunks),
            ))

        return DocumentListResponse(total=len(docs), documents=docs)

    except Exception as e:
        logger.error(f"List documents error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /documents/{doc_id} ─────────────────────────────────────

@router.get(
    "/documents/{doc_id}",
    summary="Get document details",
    description="Returns detailed information about a specific synced document, including its chunks.",
)
async def get_document(doc_id: str):
    """Get details and chunks for a specific document."""
    try:
        chunks = vector_store.get_document_chunks(doc_id)
        files = drive_connector.get_all_synced_files()
        doc_info = next((f for f in files if f["file_id"] == doc_id), None)

        if not doc_info:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

        return {
            "file_id": doc_id,
            "file_name": doc_info["file_name"],
            "mime_type": doc_info["mime_type"],
            "modified_time": doc_info["modified_time"],
            "sync_status": doc_info["sync_status"],
            "chunk_count": len(chunks),
            "chunks": [
                {
                    "chunk_index": c["chunk_index"],
                    "text_preview": c["chunk_text"][:200] + "..."
                    if len(c["chunk_text"]) > 200
                    else c["chunk_text"],
                    "char_count": c["char_count"],
                }
                for c in chunks
            ],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get document error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── DELETE /documents/{doc_id} ──────────────────────────────────

@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteDocumentResponse,
    responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Delete a document from the knowledge base",
    description="Removes a document and all its chunks from the FAISS index and SQLite metadata.",
)
async def delete_document(doc_id: str):
    """Delete a specific document and its chunks from the vector store."""
    try:
        files = drive_connector.get_all_synced_files()
        doc_info = next((f for f in files if f["file_id"] == doc_id), None)

        if not doc_info:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

        file_name = doc_info["file_name"]

        # Remove from vector store (FAISS + SQLite chunks)
        chunks_removed = vector_store.remove_document(doc_id)

        # Remove from sync tracking database
        drive_connector.sync_db.remove_file(doc_id)

        logger.info(f"Deleted document: {file_name} ({chunks_removed} chunks removed)")

        return DeleteDocumentResponse(
            status="deleted",
            doc_id=doc_id,
            file_name=file_name,
            chunks_removed=chunks_removed,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete document error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /reset ─────────────────────────────────────────────────

@router.post(
    "/reset",
    response_model=ResetResponse,
    responses={500: {"model": ErrorResponse}},
    summary="Reset the entire knowledge base",
    description="Wipes all chunks, embeddings, and sync state. Use before a full re-sync from scratch.",
)
async def reset_index():
    """Reset the entire FAISS index and all document metadata."""
    try:
        chunks_removed, docs_removed = vector_store.reset()
        drive_connector.sync_db.reset_all()
        logger.info(f"Knowledge base reset: {chunks_removed} chunks, {docs_removed} docs removed")
        return ResetResponse(
            status="reset",
            chunks_removed=chunks_removed,
            documents_removed=docs_removed,
        )
    except Exception as e:
        logger.error(f"Reset error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /health ─────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns service health status and vector index statistics.",
)
async def health_check():
    """Health check endpoint."""
    stats = vector_store.get_stats() if vector_store else {}
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        index_stats=stats,
    )

