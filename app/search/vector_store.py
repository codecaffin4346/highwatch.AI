"""
Vector Store — FAISS-backed vector search with SQLite metadata.
Supports persistence, metadata filtering, and similarity thresholds.
"""

import json
import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.config import settings
from app.processing.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS vector store with SQLite metadata for hybrid retrieval."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index_dir = settings.index_path
        self.index_file = self.index_dir / "faiss.index"
        self.db_path = settings.db_file

        # Initialize FAISS index — Inner Product on normalized vectors = cosine similarity
        self.index: Optional[faiss.IndexFlatIP] = None
        self._init_metadata_db()
        self._load_or_create_index()

    def _init_metadata_db(self):
        """Create the chunk metadata table."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    faiss_id INTEGER NOT NULL,
                    doc_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    source TEXT DEFAULT 'gdrive',
                    chunk_index INTEGER,
                    chunk_text TEXT NOT NULL,
                    char_count INTEGER,
                    metadata TEXT DEFAULT '{}'
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_file_name ON chunks(file_name)
            """)
            conn.commit()

    def _load_or_create_index(self):
        """Load existing FAISS index or create a new one."""
        if self.index_file.exists():
            try:
                self.index = faiss.read_index(str(self.index_file))
                logger.info(
                    f"Loaded FAISS index: {self.index.ntotal} vectors, "
                    f"dim={self.index.d}"
                )
                self.dimension = self.index.d
            except Exception as e:
                logger.error(f"Failed to load FAISS index: {e}")
                self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            logger.info(f"Created new FAISS index (dim={self.dimension})")

    def _save_index(self):
        """Persist the FAISS index to disk."""
        faiss.write_index(self.index, str(self.index_file))
        logger.info(f"Saved FAISS index ({self.index.ntotal} vectors)")

    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: np.ndarray,
    ) -> int:
        """
        Add chunks and their embeddings to the store.

        Args:
            chunks: List of Chunk objects.
            embeddings: np.ndarray of shape (len(chunks), dimension).

        Returns:
            Number of chunks added.
        """
        if len(chunks) == 0:
            return 0

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings"
            )

        # Starting FAISS ID
        start_id = self.index.ntotal

        # Add to FAISS
        self.index.add(embeddings)

        # Add metadata to SQLite
        with sqlite3.connect(self.db_path) as conn:
            for i, chunk in enumerate(chunks):
                faiss_id = start_id + i
                conn.execute("""
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, faiss_id, doc_id, file_name, source, chunk_index,
                     chunk_text, char_count, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    chunk.chunk_id,
                    faiss_id,
                    chunk.doc_id,
                    chunk.file_name,
                    chunk.source,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.char_count,
                    json.dumps(chunk.metadata),
                ))
            conn.commit()

        # Persist index
        self._save_index()

        logger.info(f"Added {len(chunks)} chunks to vector store (total: {self.index.ntotal})")
        return len(chunks)

    def remove_document(self, doc_id: str) -> int:
        """
        Remove all chunks for a document. Requires index rebuild since FAISS
        IndexFlatIP doesn't support removal.
        """
        with sqlite3.connect(self.db_path) as conn:
            # Count chunks to remove
            count = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchone()[0]

            if count == 0:
                return 0

            # Get all remaining chunks
            conn.row_factory = sqlite3.Row
            remaining = conn.execute(
                "SELECT * FROM chunks WHERE doc_id != ? ORDER BY faiss_id",
                (doc_id,)
            ).fetchall()

            # Delete old chunks
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.commit()

        # Rebuild FAISS index from remaining vectors
        if remaining:
            # We need to re-add all remaining vectors
            old_index = self.index
            self.index = faiss.IndexFlatIP(self.dimension)

            # Reconstruct vectors from old index
            with sqlite3.connect(self.db_path) as conn:
                for i, row in enumerate(remaining):
                    old_faiss_id = row["faiss_id"]
                    vec = old_index.reconstruct(old_faiss_id).reshape(1, -1)
                    self.index.add(vec)

                    # Update faiss_id
                    conn.execute(
                        "UPDATE chunks SET faiss_id = ? WHERE chunk_id = ?",
                        (i, row["chunk_id"])
                    )
                conn.commit()
        else:
            self.index = faiss.IndexFlatIP(self.dimension)

        self._save_index()
        logger.info(f"Removed {count} chunks for doc_id={doc_id}")
        return count

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: Optional[float] = None,
        filter_files: Optional[List[str]] = None,
        filter_doc_ids: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Search for similar chunks.

        Args:
            query_embedding: Query vector of shape (dimension,).
            top_k: Number of results to return.
            threshold: Minimum similarity score (default from settings).
            filter_files: Optional list of filenames to filter by.
            filter_doc_ids: Optional list of doc_ids to filter by.

        Returns:
            List of dicts with chunk info and similarity scores.
        """
        if self.index.ntotal == 0:
            logger.warning("Empty index — no results")
            return []

        threshold = threshold or settings.SIMILARITY_THRESHOLD

        # Search FAISS — fetch more results than needed for post-filtering
        fetch_k = min(top_k * 3, self.index.ntotal)
        query_vec = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_vec, fetch_k)

        results = []
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            for score, faiss_id in zip(scores[0], indices[0]):
                if faiss_id == -1:
                    continue

                if score < threshold:
                    continue

                # Fetch metadata
                row = conn.execute(
                    "SELECT * FROM chunks WHERE faiss_id = ?", (int(faiss_id),)
                ).fetchone()

                if not row:
                    continue

                row_dict = dict(row)

                # Apply metadata filters
                if filter_files and row_dict["file_name"] not in filter_files:
                    continue
                if filter_doc_ids and row_dict["doc_id"] not in filter_doc_ids:
                    continue

                results.append({
                    "chunk_id": row_dict["chunk_id"],
                    "doc_id": row_dict["doc_id"],
                    "file_name": row_dict["file_name"],
                    "source": row_dict["source"],
                    "chunk_index": row_dict["chunk_index"],
                    "text": row_dict["chunk_text"],
                    "score": float(score),
                    "metadata": json.loads(row_dict.get("metadata", "{}")),
                })

                if len(results) >= top_k:
                    break

        logger.info(
            f"Search returned {len(results)} results (threshold={threshold})"
        )
        return results

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get all chunks for a specific document."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
                (doc_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_stats(self) -> Dict:
        """Get store statistics."""
        with sqlite3.connect(self.db_path) as conn:
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            total_docs = conn.execute(
                "SELECT COUNT(DISTINCT doc_id) FROM chunks"
            ).fetchone()[0]

        return {
            "total_vectors": self.index.ntotal,
            "total_chunks": total_chunks,
            "total_documents": total_docs,
            "dimension": self.dimension,
        }

    def reset(self) -> Tuple[int, int]:
        """
        Wipe the entire FAISS index and chunk metadata table.

        Returns:
            Tuple of (chunks_removed, docs_removed).
        """
        with sqlite3.connect(self.db_path) as conn:
            chunks_removed = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            docs_removed = conn.execute(
                "SELECT COUNT(DISTINCT doc_id) FROM chunks"
            ).fetchone()[0]
            conn.execute("DELETE FROM chunks")
            conn.commit()

        # Rebuild empty FAISS index
        self.index = faiss.IndexFlatIP(self.dimension)
        self._save_index()

        logger.info(
            f"Reset complete: removed {chunks_removed} chunks, {docs_removed} documents"
        )
        return chunks_removed, docs_removed
