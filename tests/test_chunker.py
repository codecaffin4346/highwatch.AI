"""
Tests for the document chunker.
"""

import pytest
from app.processing.chunker import chunk_document, _split_text, Chunk


class TestSplitText:
    """Test the recursive text splitter."""

    def test_short_text_no_split(self):
        """Text shorter than chunk_size should return as-is."""
        text = "Hello world, this is a short text."
        result = _split_text(text, chunk_size=100, chunk_overlap=20)
        assert len(result) == 1
        assert result[0] == text

    def test_paragraph_split(self):
        """Should split on double newline first."""
        text = "Paragraph one content here.\n\nParagraph two content here.\n\nParagraph three content here."
        result = _split_text(text, chunk_size=50, chunk_overlap=10)
        assert len(result) >= 2
        assert all(len(chunk) <= 50 for chunk in result)

    def test_sentence_split(self):
        """Should fall through to sentence splitting when paragraphs are too large."""
        text = "First sentence here. Second sentence here. Third sentence here. Fourth sentence here."
        result = _split_text(text, chunk_size=50, chunk_overlap=10)
        assert len(result) >= 2

    def test_empty_text(self):
        """Empty text should return empty list."""
        result = _split_text("", chunk_size=100, chunk_overlap=20)
        assert result == []

    def test_whitespace_only(self):
        """Whitespace-only text should return empty list."""
        result = _split_text("   \n\n  ", chunk_size=100, chunk_overlap=20)
        assert result == []


class TestChunkDocument:
    """Test the full document chunking pipeline."""

    def test_basic_chunking(self):
        """Basic chunking should produce Chunk objects with correct metadata."""
        text = "This is a test document. " * 100  # ~2500 chars
        chunks = chunk_document(
            text=text,
            doc_id="test_id_123",
            file_name="test.pdf",
            source="gdrive",
            chunk_size=500,
            chunk_overlap=50,
        )

        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)
        assert all(c.doc_id == "test_id_123" for c in chunks)
        assert all(c.file_name == "test.pdf" for c in chunks)
        assert all(c.source == "gdrive" for c in chunks)

        # Check chunk indices are sequential
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_empty_text_returns_no_chunks(self):
        """Empty text should produce no chunks."""
        chunks = chunk_document(
            text="",
            doc_id="empty_doc",
            file_name="empty.txt",
        )
        assert chunks == []

    def test_chunk_ids_are_unique(self):
        """Each chunk should have a unique ID."""
        text = "Sentence one. Sentence two. Sentence three. " * 50
        chunks = chunk_document(
            text=text,
            doc_id="unique_test",
            file_name="unique.txt",
            chunk_size=200,
            chunk_overlap=20,
        )
        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_extra_metadata(self):
        """Extra metadata should be attached to each chunk."""
        text = "Test content for metadata." * 20
        chunks = chunk_document(
            text=text,
            doc_id="meta_test",
            file_name="meta.pdf",
            extra_metadata={"mime_type": "application/pdf", "page": 1},
            chunk_size=200,
            chunk_overlap=20,
        )

        for chunk in chunks:
            assert "mime_type" in chunk.metadata
            assert chunk.metadata["mime_type"] == "application/pdf"

    def test_to_dict(self):
        """Chunk.to_dict() should return a proper dictionary."""
        text = "Some text content here." * 20
        chunks = chunk_document(
            text=text,
            doc_id="dict_test",
            file_name="dict.txt",
            chunk_size=200,
            chunk_overlap=20,
        )

        for chunk in chunks:
            d = chunk.to_dict()
            assert isinstance(d, dict)
            assert "chunk_id" in d
            assert "doc_id" in d
            assert "text" in d
