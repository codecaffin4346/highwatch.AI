"""
Embedding Layer — SentenceTransformers batch embedding with caching.
Uses all-MiniLM-L6-v2 (384-dim) by default for fast, high-quality embeddings.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Simple file-based embedding cache to avoid re-computation."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: Dict[str, np.ndarray] = {}

    def _hash_text(self, text: str) -> str:
        """Generate a cache key from text content."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]

    def get(self, text: str) -> Optional[np.ndarray]:
        """Retrieve cached embedding for a text."""
        key = self._hash_text(text)

        # Check memory first
        if key in self._memory_cache:
            return self._memory_cache[key]

        # Check disk
        cache_file = self.cache_dir / f"{key}.npy"
        if cache_file.exists():
            embedding = np.load(str(cache_file))
            self._memory_cache[key] = embedding
            return embedding

        return None

    def put(self, text: str, embedding: np.ndarray) -> None:
        """Cache an embedding for a text."""
        key = self._hash_text(text)
        self._memory_cache[key] = embedding
        cache_file = self.cache_dir / f"{key}.npy"
        np.save(str(cache_file), embedding)

    def get_batch(self, texts: List[str]) -> tuple:
        """
        Check cache for a batch of texts.
        Returns (cached_embeddings_dict, uncached_indices).
        """
        cached = {}
        uncached_indices = []

        for i, text in enumerate(texts):
            emb = self.get(text)
            if emb is not None:
                cached[i] = emb
            else:
                uncached_indices.append(i)

        return cached, uncached_indices


class Embedder:
    """SentenceTransformers embedding engine with batch processing and caching."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.batch_size = settings.EMBEDDING_BATCH_SIZE
        self._model = None

        # Initialize cache
        cache_dir = settings.index_path / "embedding_cache"
        self.cache = EmbeddingCache(cache_dir)

        logger.info(f"Embedder initialized with model: {self.model_name}")

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first use."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(
                f"Model loaded. Embedding dimension: {self._model.get_sentence_embedding_dimension()}"
            )
        return self._model

    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()

    def embed_texts(
        self,
        texts: List[str],
        use_cache: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Embed a batch of texts with caching support.

        Args:
            texts: List of text strings to embed.
            use_cache: Whether to use the embedding cache.
            normalize: Whether to L2-normalize embeddings (for cosine similarity via dot product).

        Returns:
            np.ndarray of shape (len(texts), dimension).
        """
        if not texts:
            return np.array([])

        n = len(texts)
        dim = self.dimension
        result = np.zeros((n, dim), dtype=np.float32)

        if use_cache:
            cached, uncached_indices = self.cache.get_batch(texts)

            # Fill in cached embeddings
            for idx, emb in cached.items():
                result[idx] = emb

            if uncached_indices:
                # Embed only uncached texts
                uncached_texts = [texts[i] for i in uncached_indices]
                logger.info(
                    f"Embedding {len(uncached_texts)} texts "
                    f"({len(cached)} cached, {len(uncached_texts)} new)"
                )
                new_embeddings = self.model.encode(
                    uncached_texts,
                    batch_size=self.batch_size,
                    show_progress_bar=len(uncached_texts) > 10,
                    normalize_embeddings=normalize,
                )

                for i, idx in enumerate(uncached_indices):
                    result[idx] = new_embeddings[i]
                    self.cache.put(texts[idx], new_embeddings[i])
            else:
                logger.info(f"All {n} texts served from cache")
        else:
            logger.info(f"Embedding {n} texts (cache disabled)")
            result = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=n > 10,
                normalize_embeddings=normalize,
            )

        # Ensure normalization
        if normalize:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            norms[norms == 0] = 1  # avoid division by zero
            result = result / norms

        return result.astype(np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """
        Embed a single query string.

        Args:
            query: The search query.
            normalize: Whether to L2-normalize.

        Returns:
            np.ndarray of shape (dimension,).
        """
        embedding = self.model.encode(
            [query],
            normalize_embeddings=normalize,
        )[0]
        return embedding.astype(np.float32)
