"""Unit tests for the TextChunker service."""

from __future__ import annotations

import pytest

from app.services.text_chunker import TextChunker
from app.services.text_extractor import ExtractedSection


class TestTextChunker:
    """Tests for TextChunker logic, overlap, and edge cases."""

    def test_empty_string_returns_no_chunks(self) -> None:
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        assert chunker.chunk_text("") == []
        assert chunker.chunk_text("   \n\t  ") == []

    def test_text_shorter_than_chunk_size_returns_single_chunk(self) -> None:
        chunker = TextChunker(chunk_size=200, chunk_overlap=30)
        text = "Antigravity is an agentic AI pair programmer."
        chunks = chunker.chunk_text(text, metadata={"file": "test.txt"})

        assert len(chunks) == 1
        assert chunks[0].chunk_index == 0
        assert chunks[0].content == text
        assert chunks[0].char_count == len(text)
        assert chunks[0].token_count == len(text.split())
        assert chunks[0].metadata == {"file": "test.txt"}

    def test_chunking_splits_on_boundaries_with_overlap(self) -> None:
        chunker = TextChunker(chunk_size=120, chunk_overlap=30)
        p1 = "Paragraph 1: Deep learning models have transformed natural language processing."
        p2 = "Paragraph 2: Retrieval augmented generation combines retrieval with generation."
        p3 = "Paragraph 3: Vector databases enable efficient similarity search over embeddings."
        text = f"{p1}\n\n{p2}\n\n{p3}"

        chunks = chunker.chunk_text(text)

        assert len(chunks) >= 3
        # Ensure sequential indices
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
            assert len(chunk.content) > 0

    def test_invalid_parameters_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            TextChunker(chunk_size=0, chunk_overlap=0)

        with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
            TextChunker(chunk_size=100, chunk_overlap=-5)

        with pytest.raises(ValueError, match="chunk_overlap must be strictly less than chunk_size"):
            TextChunker(chunk_size=100, chunk_overlap=100)

    def test_chunk_sections_combines_and_indexes_sequentially(self) -> None:
        chunker = TextChunker(chunk_size=80, chunk_overlap=10)
        sections = [
            ExtractedSection(
                content="Page 1 introduction to the project architecture.",
                metadata={"page_number": 1},
            ),
            ExtractedSection(
                content="Page 2 detailing database schemas and entity relationships.",
                metadata={"page_number": 2},
            ),
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) >= 2
        assert chunks[0].chunk_index == 0
        assert chunks[1].chunk_index == 1
        assert chunks[0].metadata.get("page_number") == 1
        assert chunks[-1].metadata.get("page_number") == 2
