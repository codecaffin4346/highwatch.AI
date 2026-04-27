"""
Tests for the embedding layer.
"""

import numpy as np
import pytest
from app.embedding.embedder import Embedder


@pytest.fixture(scope="module")
def embedder():
    """Create a shared embedder instance (model loading is expensive)."""
    return Embedder()


class TestEmbedder:
    """Test the SentenceTransformers embedding engine."""

    def test_embed_single_query(self, embedder):
        """Single query should return correct dimension vector."""
        embedding = embedder.embed_query("What is the refund policy?")
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (embedder.dimension,)

    def test_embed_batch(self, embedder):
        """Batch embedding should return correct shape."""
        texts = [
            "First document about policies.",
            "Second document about procedures.",
            "Third document about operations.",
        ]
        embeddings = embedder.embed_texts(texts)
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, embedder.dimension)

    def test_embeddings_are_normalized(self, embedder):
        """Embeddings should be L2-normalized (unit vectors)."""
        texts = ["Test normalization of embeddings."]
        embeddings = embedder.embed_texts(texts, normalize=True)
        norm = np.linalg.norm(embeddings[0])
        assert abs(norm - 1.0) < 1e-5

    def test_similar_texts_high_similarity(self, embedder):
        """Semantically similar texts should have high cosine similarity."""
        emb1 = embedder.embed_query("company refund policy")
        emb2 = embedder.embed_query("return and refund guidelines")
        emb3 = embedder.embed_query("quantum physics equations")

        sim_similar = np.dot(emb1, emb2)
        sim_different = np.dot(emb1, emb3)

        assert sim_similar > sim_different

    def test_empty_batch(self, embedder):
        """Empty batch should return empty array."""
        embeddings = embedder.embed_texts([])
        assert len(embeddings) == 0

    def test_caching(self, embedder):
        """Second call with same text should use cache."""
        text = "This is a caching test sentence."
        emb1 = embedder.embed_texts([text], use_cache=True)
        emb2 = embedder.embed_texts([text], use_cache=True)
        np.testing.assert_array_almost_equal(emb1, emb2)
