"""Unit tests for the TextChunker service."""

from __future__ import annotations

import pytest

from app.services.text_chunker import TextChunker, estimate_tokens, extract_document_headings
from app.services.text_extractor import ExtractedSection


class TestTextChunker:
    """Tests for TextChunker logic, overlap, heading tracking, and edge cases."""

    def test_defaults_are_1000_chars_and_150_overlap(self) -> None:
        chunker = TextChunker()
        assert chunker.chunk_size == 1000
        assert chunker.chunk_overlap == 150
        assert chunker.min_chunk_chars == 120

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
        assert chunks[0].token_count == estimate_tokens(text)
        assert chunks[0].metadata == {"file": "test.txt"}

    def test_chunking_splits_on_boundaries_with_overlap_and_strict_size_bound(self) -> None:
        chunker = TextChunker(chunk_size=120, chunk_overlap=30)
        p1 = "Paragraph 1: Deep learning models have transformed natural language processing."
        p2 = "Paragraph 2: Retrieval augmented generation combines retrieval with generation."
        p3 = "Paragraph 3: Vector databases enable efficient similarity search over embeddings."
        text = f"{p1}\n\n{p2}\n\n{p3}"

        chunks = chunker.chunk_text(text)

        assert len(chunks) >= 3
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
            assert len(chunk.content) > 0
            assert len(chunk.content) <= 120

    def test_merge_splits_never_exceeds_chunk_size_after_overlap_backtrack(self) -> None:
        chunker = TextChunker(chunk_size=100, chunk_overlap=40, min_chunk_chars=0)
        sentences = [f"Sentence {i:02d} has twentyfive chars." for i in range(12)]
        text = " ".join(sentences)
        chunks = chunker.chunk_text(text)

        assert len(chunks) >= 3
        for chunk in chunks:
            assert len(chunk.content) <= 100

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

    def test_cover_page_does_not_merge_into_toc_page(self) -> None:
        """Short Page 1 cover metadata must stay separate from Page 2 Table of Contents."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(
                content="La Fabrica Educativa y el Operador\nJorge Lopez Lafuente • Founder, Jala Group",
                metadata={"page_number": 1},
            ),
            ExtractedSection(
                content=(
                    "Indice del contenido:\n"
                    "Capitulo 1 Fundamentos de la educacion productiva.\n"
                    "Capitulo 2 El modelo de la Fabrica de Software y formacion dual en Bolivia.\n"
                    "Capitulo 3 Expansion hacia la industria tecnologica global."
                ),
                metadata={"page_number": 2},
            ),
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 2
        assert "Jorge Lopez Lafuente" in chunks[0].content
        assert "Indice del contenido" not in chunks[0].content
        assert "Indice del contenido" in chunks[1].content

    def test_micro_chunk_consolidation_within_same_section_merges_forward(self) -> None:
        """Micro-chunk within the same section merges forward into subsequent body chunk."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(
                content="Nota introductoria breve.",
                metadata={"page_number": 3},
            ),
            ExtractedSection(
                content=(
                    "Desarrollo amplio de la arquitectura del sistema de conocimiento con "
                    "multiples ejemplos tecnicos y explicaciones detalladas del flujo completo."
                ),
                metadata={"page_number": 4},
            ),
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 1
        assert "Nota introductoria breve." in chunks[0].content
        assert "Desarrollo amplio" in chunks[0].content
        assert chunks[0].metadata.get("page_number") == 3

    def test_micro_chunk_before_new_chapter_merges_backward_not_across_chapters(self) -> None:
        """A short trailing note in Chapter 1 must not merge forward into Chapter 2."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_chars=120)
        sections = [
            ExtractedSection(
                content=(
                    "Capitulo 1: Introduccion detallada\n"
                    "El ecosistema y la mision institucional con alcance regional y formacion intensiva de nuevo talento."
                ),
                metadata={"page_number": 1},
            ),
            ExtractedSection(
                content="Nota breve.",
                metadata={"page_number": 2},
            ),
            ExtractedSection(
                content=(
                    "Capitulo 2: Metodologias practicas\n"
                    "Aprendizaje en proyectos reales de desarrollo con mentoria personalizada en la empresa de software."
                ),
                metadata={"page_number": 3},
            ),
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 2
        assert "Capitulo 1" in chunks[0].content
        assert "Nota breve." in chunks[0].content
        assert "Capitulo 2" in chunks[1].content
        assert "Nota breve." not in chunks[1].content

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
            ),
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
            ExtractedSection(content="Intro corta.", metadata={"page": 1}),
            ExtractedSection(
                content="Parrafo solido numero uno con suficiente extension de caracteres para superar el umbral minimo configurado.",
                metadata={"page": 2},
            ),
            ExtractedSection(content="Intermedio.", metadata={"page": 3}),
            ExtractedSection(
                content="Parrafo solido numero dos con suficiente extension de caracteres para superar el umbral minimo configurado.",
                metadata={"page": 4},
            ),
            ExtractedSection(content="Outro corto.", metadata={"page": 5}),
        ]

        chunks = chunker.chunk_sections(sections)

        assert len(chunks) == 2
        for expected_idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == expected_idx

    def test_markdown_and_txt_sections_update_section_heading_per_heading_block(self) -> None:
        """Headings inside a single .md or .txt section must update chunk section_heading dynamically."""
        md_content = (
            "# Capítulo 1: Orígenes\n\n"
            + ("Historia inicial de la institución educativa. " * 12)
            + "\n\n## Capítulo 2: El Operador\n\n"
            + ("Modelo práctico de ingeniería de software en equipos reales. " * 12)
            + "\n\n## Bibliografía\n\n"
            + ("Referencias académicas y fuentes primarias consultadas. " * 5)
        )
        chunker = TextChunker(chunk_size=300, chunk_overlap=30, min_chunk_chars=80)
        sections = [ExtractedSection(content=md_content, metadata={"source_type": "md"})]

        chunks = chunker.chunk_sections(sections)
        headings_seen = [c.metadata.get("section_heading") for c in chunks]

        assert "# Capítulo 1: Orígenes" in headings_seen
        assert "## Capítulo 2: El Operador" in headings_seen
        assert "## Bibliografía" in headings_seen
        # Verify Chapter 2 text does not inherit Chapter 1 heading
        ch2_chunks = [c for c in chunks if "Modelo práctico" in c.content]
        assert ch2_chunks
        assert all(c.metadata.get("section_heading") == "## Capítulo 2: El Operador" for c in ch2_chunks)

        extracted_toc = extract_document_headings(sections)
        assert extracted_toc == [
            "# Capítulo 1: Orígenes",
            "## Capítulo 2: El Operador",
            "## Bibliografía",
        ]
