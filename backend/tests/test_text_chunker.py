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

    def test_micro_chunk_consolidation_at_beginning_merges_forward(self) -> None:
        """Micro-chunk at the start of document merges forward into subsequent chunk."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(
                content="La Fabrica Educativa y el Operador\nJorge Lopez Lafuente • Founder, Jala Group",
                metadata={"page_number": 1},
            ),  # ~78 characters (< 120)
            ExtractedSection(
                content=(
                    "Indice del contenido: Capitulo 1 Fundamentos de la educacion productiva. "
                    "Capitulo 2 El modelo de la Fabrica de Software y formacion dual en Bolivia. "
                    "Capitulo 3 Expansion hacia la industria tecnologica global."
                ),
                metadata={"page_number": 2},
            ),  # ~225 characters
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 1
        assert chunks[0].chunk_index == 0
        assert "Jorge Lopez Lafuente" in chunks[0].content
        assert "Indice del contenido" in chunks[0].content
        assert chunks[0].char_count == len(chunks[0].content)
        assert chunks[0].metadata.get("page_number") == 1

    def test_micro_chunk_consolidation_in_middle_merges_forward(self) -> None:
        """Micro-chunk in the middle merges forward into the following chunk."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(
                content=(
                    "Capitulo 1: Introduccion detallada al ecosistema y la mision institucional "
                    "con alcance regional y formacion intensiva de nuevo talento."
                ),
                metadata={"page_number": 1},
            ),
            ExtractedSection(
                content="Nota breve.",
                metadata={"page_number": 2},
            ),  # 11 chars (< 120)
            ExtractedSection(
                content=(
                    "Capitulo 2: Metodologias de aprendizaje practico en proyectos reales de "
                    "desarrollo con mentoria personalizada en la empresa de software."
                ),
                metadata={"page_number": 3},
            ),
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 2
        assert chunks[0].chunk_index == 0
        assert chunks[1].chunk_index == 1
        assert "Nota breve." in chunks[1].content
        assert "Capitulo 2" in chunks[1].content

    def test_micro_chunk_consolidation_at_end_merges_backward(self) -> None:
        """Trailing micro-chunk at the end of the document merges backward into previous chunk."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(
                content=(
                    "Capitulo final: Conclusiones y recomendaciones para la transformacion de la educacion superior en la era digital."
                ),
                metadata={"page_number": 10},
            ),
            ExtractedSection(
                content="Fin del tomo.",
                metadata={"page_number": 11},
            ),  # 13 chars (< 120)
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 1
        assert chunks[0].chunk_index == 0
        assert "Capitulo final" in chunks[0].content
        assert "Fin del tomo." in chunks[0].content
        assert chunks[0].char_count == len(chunks[0].content)

    def test_micro_chunk_consolidation_sequential_indices(self) -> None:
        """Consolidated chunks must always maintain consecutive indices 0..N-1 without gaps."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(content="Intro corta.", metadata={"page": 1}),  # 12 chars -> merges forward
            ExtractedSection(
                content="Parrafo solido numero uno con suficiente extension de caracteres para superar el umbral minimo configurado.",
                metadata={"page": 2},
            ),
            ExtractedSection(content="Intermedio.", metadata={"page": 3}),  # 11 chars -> merges forward
            ExtractedSection(
                content="Parrafo solido numero dos con suficiente extension de caracteres para superar el umbral minimo configurado.",
                metadata={"page": 4},
            ),
            ExtractedSection(content="Outro corto.", metadata={"page": 5}),  # 12 chars -> merges backward
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 2
        for expected_idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == expected_idx
