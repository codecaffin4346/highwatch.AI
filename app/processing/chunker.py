"""
Document Chunker — Recursive character splitting with metadata.
Produces semantically meaningful chunks for embedding.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A text chunk with metadata."""
    chunk_id: str
    doc_id: str
    file_name: str
    source: str
    chunk_index: int
    text: str
    char_count: int
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "char_count": self.char_count,
            "metadata": self.metadata,
        }


# Splitting hierarchy — try larger separators first for semantic coherence
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def _generate_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    """Generate a deterministic chunk ID."""
    content = f"{doc_id}:{chunk_index}:{text[:100]}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """
    Recursively split text using a hierarchy of separators.
    Falls through to smaller separators when chunks are still too large.
    """
    if separators is None:
        separators = SEPARATORS

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    # Find the best separator that produces splits
    chosen_separator = separators[-1]  # fallback to space
    for sep in separators:
        if sep in text:
            chosen_separator = sep
            break

    # Split on the chosen separator
    splits = text.split(chosen_separator)

    # Merge small splits into chunks of appropriate size
    chunks = []
    current_chunk = ""

    for split in splits:
        candidate = (
            current_chunk + chosen_separator + split
            if current_chunk
            else split
        )

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            # Save current chunk if it has content
            if current_chunk.strip():
                chunks.append(current_chunk.strip())

            # If the split itself is too large, recurse with next separator
            if len(split) > chunk_size:
                remaining_seps = separators[separators.index(chosen_separator) + 1:]
                if remaining_seps:
                    sub_chunks = _split_text(
                        split, chunk_size, chunk_overlap, remaining_seps
                    )
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    # Hard split at chunk_size as last resort
                    for i in range(0, len(split), chunk_size - chunk_overlap):
                        hard_chunk = split[i : i + chunk_size]
                        if hard_chunk.strip():
                            chunks.append(hard_chunk.strip())
                    current_chunk = ""
            else:
                current_chunk = split

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def _add_overlap(chunks: List[str], overlap: int) -> List[str]:
    """Add overlap between consecutive chunks for context continuity."""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1][-overlap:]
        overlapped.append(prev_tail + " " + chunks[i])

    return overlapped


def chunk_document(
    text: str,
    doc_id: str,
    file_name: str,
    source: str = "gdrive",
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    extra_metadata: Optional[Dict] = None,
) -> List[Chunk]:
    """
    Split a document into chunks with metadata.

    Args:
        text: The full document text.
        doc_id: Unique document identifier (e.g., Drive file ID).
        file_name: Original filename.
        source: Data source identifier.
        chunk_size: Max characters per chunk (default from settings).
        chunk_overlap: Overlap characters between chunks (default from settings).
        extra_metadata: Additional metadata to attach to each chunk.

    Returns:
        List of Chunk objects with metadata.
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    if not text.strip():
        logger.warning(f"Empty text for document {file_name}, returning no chunks")
        return []

    # Split into raw chunks
    raw_chunks = _split_text(text, chunk_size, chunk_overlap)

    # Add overlap for context continuity
    overlapped_chunks = _add_overlap(raw_chunks, chunk_overlap)

    # Build Chunk objects with metadata
    chunks = []
    for idx, chunk_text in enumerate(overlapped_chunks):
        if not chunk_text.strip():
            continue

        chunk_id = _generate_chunk_id(doc_id, idx, chunk_text)
        metadata = {
            "source": source,
            "total_chunks": len(overlapped_chunks),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        chunk = Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            file_name=file_name,
            source=source,
            chunk_index=idx,
            text=chunk_text,
            char_count=len(chunk_text),
            metadata=metadata,
        )
        chunks.append(chunk)

    logger.info(
        f"Chunked '{file_name}': {len(text)} chars → {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks
