"""
API Schemas — Pydantic request/response models for all endpoints.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Sync Endpoints ──────────────────────────────────────────────

class SyncRequest(BaseModel):
    """Request body for POST /sync-drive."""
    folder_id: Optional[str] = Field(
        None,
        description="Google Drive folder ID to sync. If empty, syncs the configured default folder.",
        examples=["1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms"],
    )


class SyncResponse(BaseModel):
    """Response body for POST /sync-drive."""
    status: str = Field(..., description="Sync status message")
    documents_synced: int = Field(..., description="Number of new/updated documents synced")
    documents_skipped: int = Field(..., description="Number of unchanged documents skipped")
    total_chunks: int = Field(0, description="Total chunks created from synced documents")
    documents: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Details of synced documents"
    )


# ── Ask Endpoints ───────────────────────────────────────────────

class AskRequest(BaseModel):
    """Request body for POST /ask."""
    query: str = Field(
        ...,
        description="The question to ask against synced documents",
        examples=["What is our company refund policy?"],
        min_length=3,
    )
    top_k: int = Field(
        5,
        description="Number of most relevant chunks to retrieve",
        ge=1,
        le=20,
    )
    filter_files: Optional[List[str]] = Field(
        None,
        description="Optional list of filenames to restrict the search to",
        examples=[["policy.pdf", "handbook.docx"]],
    )


class AskResponse(BaseModel):
    """Response body for POST /ask."""
    answer: str = Field(..., description="AI-generated answer grounded in documents")
    sources: List[str] = Field(
        default_factory=list,
        description="Source document filenames used to generate the answer"
    )
    confidence: float = Field(
        ...,
        description="Confidence score between 0 and 1",
        ge=0.0,
        le=1.0,
    )
    chunks_used: int = Field(..., description="Number of document chunks used")


# ── Document Endpoints ──────────────────────────────────────────

class DocumentInfo(BaseModel):
    """Info about a synced document."""
    file_id: str
    file_name: str
    mime_type: str
    modified_time: str
    sync_status: str
    synced_at: Optional[str] = None
    chunk_count: int = 0


class DocumentListResponse(BaseModel):
    """Response for GET /documents."""
    total: int
    documents: List[DocumentInfo]


# ── Health Check ────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str = "healthy"
    version: str = "1.0.0"
    index_stats: Dict[str, Any] = Field(default_factory=dict)


# ── Delete / Reset ────────────────────────────────────────────

class DeleteDocumentResponse(BaseModel):
    """Response for DELETE /documents/{doc_id}."""
    status: str
    doc_id: str
    file_name: str
    chunks_removed: int


class ResetResponse(BaseModel):
    """Response for POST /reset."""
    status: str
    chunks_removed: int
    documents_removed: int


# ── Error Response ──────────────────────────────────────────────

class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
