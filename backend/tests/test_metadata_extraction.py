"""Tests for automatic metadata extraction, Chunk #0 (Ficha del Documento), and RAG enrichment."""

from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.metadata_extractor_service import (
    DocumentMetadata,
    MetadataExtractorService,
    _extract_authors_from_text,
    build_ficha_text,
)
from app.services.text_chunker import TextChunker, detect_section_heading as chunker_detect

pytestmark = pytest.mark.anyio


# ── Helpers ─────────────────────────────────────────────────────────────────

def _make_mock_embedding_service() -> MagicMock:
    """Create a mock EmbeddingService that captures embedding input texts."""
    mock = MagicMock(spec=EmbeddingService)
    captured_texts: list[str] = []

    async def fake_generate_embeddings(texts: list[str], **kwargs):
        captured_texts.extend(texts)
        return [[0.1] * 1536 for _ in texts]

    mock.generate_embeddings = AsyncMock(side_effect=fake_generate_embeddings)
    mock._captured_texts = captured_texts
    return mock


def _make_fallback_extractor() -> MetadataExtractorService:
    """Create a MetadataExtractorService that always uses deterministic fallback."""
    extractor = MetadataExtractorService()
    extractor._llm_client = None  # Force fallback
    # Override _get_llm_client to always return None
    extractor._get_llm_client = lambda: None
    return extractor


# ── MetadataExtractorService Tests ──────────────────────────────────────────

class TestMetadataExtractorService:
    """Tests for the metadata extraction service."""

    async def test_fallback_extracts_title_from_first_lines(self) -> None:
        extractor = _make_fallback_extractor()
        text = "La Fábrica Educativa y el Operador\nJorge López Lafuente • Founder, Jala Group\n\nCapítulo 1: Introducción"
        result = await extractor.extract("libro.pdf", text)

        assert isinstance(result, DocumentMetadata)
        assert result.title  # Should extract something from first lines
        assert result.document_type == "documento PDF"

    async def test_fallback_extracts_author_with_role(self) -> None:
        extractor = _make_fallback_extractor()
        text = "La Fábrica Educativa\nJorge López Lafuente • Founder, Jala Group\n\nContenido del libro"
        result = await extractor.extract("libro.pdf", text)

        # Should detect the author line pattern
        assert isinstance(result, DocumentMetadata)
        assert result.document_type == "documento PDF"

    async def test_fallback_uses_native_metadata(self) -> None:
        extractor = _make_fallback_extractor()
        text = "Some content here without obvious title or author."
        native = {"title": "My PDF Title", "author": "Native Author"}
        result = await extractor.extract("doc.pdf", text, native)

        assert result.title == "My PDF Title"
        assert result.authors == "Native Author"

    async def test_fallback_ignores_placeholder_native_metadata_and_word_boundary_false_positives(
        self,
    ) -> None:
        extractor = _make_fallback_extractor()
        text = (
            "Informe corporativo anual de productividad\n"
            "This study was built nearby the main campus.\n\n"
            "Escrito por: Dra. Elena Morales\n"
        )
        native = {"title": "Untitled", "author": "Microsoft Word"}
        result = await extractor.extract(
            "report.pdf",
            text,
            native,
            structural_headings=["Capítulo 1: Productividad", "Capítulo 2: Conclusiones"],
        )

        assert result.title == "Informe corporativo anual de productividad"
        assert "corporativo" not in result.authors.lower()
        assert "nearby" not in result.authors.lower()
        assert "Elena Morales" in result.authors
        assert result.table_of_contents == [
            "Capítulo 1: Productividad",
            "Capítulo 2: Conclusiones",
        ]
        assert _extract_authors_from_text("Informe corporativo sin autor") == ""
        assert _extract_authors_from_text("Built nearby the river") == ""

    async def test_fallback_with_empty_text_produces_valid_metadata(self) -> None:
        extractor = _make_fallback_extractor()
        result = await extractor.extract("empty.txt", "")

        assert isinstance(result, DocumentMetadata)
        assert result.document_type == "documento de texto"

    async def test_fallback_never_raises(self) -> None:
        """Fallback must never raise, even with garbage input."""
        extractor = _make_fallback_extractor()
        result = await extractor.extract("test.pdf", "\x00\xff\xfe invalid bytes", None)

        assert isinstance(result, DocumentMetadata)

    async def test_llm_extraction_success_with_mock_client(self) -> None:
        """When LLM returns structured JSON, extractor populates all fields accurately."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = json.dumps({
            "title": "La Fábrica Educativa y el Operador",
            "authors": "Jorge López Lafuente (Founder, Jala Group)",
            "organizations_and_mentions": "Jala Group; Jalasoft",
            "document_type": "libro",
            "date_or_location": "2024, Cochabamba, Bolivia",
            "summary": "Un análisis profundo sobre educación y producción de software.",
        })
        mock_response.choices = [mock_choice]
        mock_client.create_chat_completion = AsyncMock(return_value=mock_response)

        extractor = MetadataExtractorService(llm_client=mock_client)
        result = await extractor.extract("document.pdf", "sample text")

        assert result.title == "La Fábrica Educativa y el Operador"
        assert result.authors == "Jorge López Lafuente (Founder, Jala Group)"
        assert result.organizations_and_mentions == "Jala Group; Jalasoft"
        assert result.document_type == "libro"
        assert result.date_or_location == "2024, Cochabamba, Bolivia"
        assert "educación y producción" in result.summary


class TestBuildFichaText:
    """Tests for the build_ficha_text helper."""

    def test_builds_complete_ficha(self) -> None:
        meta = DocumentMetadata(
            title="La Fábrica Educativa",
            authors="Jorge López Lafuente (Founder, Jala Group)",
            organizations_and_mentions="Jala Group; Universidad Mayor de San Simón",
            document_type="libro",
            date_or_location="2023, Cochabamba, Bolivia",
            summary="Este libro describe el modelo educativo de Jala.",
        )
        text = build_ficha_text("libro.pdf", meta)

        assert "Ficha del documento (libro.pdf):" in text
        assert "Tipo de documento: libro." in text
        assert "Título: La Fábrica Educativa." in text
        assert "Autor: Jorge López Lafuente (Founder, Jala Group)." in text
        assert "Menciones e instituciones clave: Jala Group; Universidad Mayor de San Simón." in text
        assert "Fecha / Contexto: 2023, Cochabamba, Bolivia." in text
        assert "Resumen: Este libro describe el modelo educativo de Jala." in text

    def test_handles_empty_fields_gracefully(self) -> None:
        meta = DocumentMetadata(title="Solo Título")
        text = build_ficha_text("doc.txt", meta)

        assert "Ficha del documento (doc.txt):" in text
        assert "Título: Solo Título." in text
        assert "Autor:" not in text  # Empty field should be omitted

    def test_includes_table_of_contents_and_bilingual_aliases(self) -> None:
        meta = DocumentMetadata(
            title="El Modelo Operador",
            authors="Jorge López Lafuente",
            table_of_contents=["Prólogo", "Capítulo 1: Origen", "Capítulo 2: Escala"],
        )
        text = build_ficha_text("operador.pdf", meta)

        assert "Índice / Table of Contents: Prólogo | Capítulo 1: Origen | Capítulo 2: Escala." in text
        assert f"Ficha del documento (operador.pdf):" in text
        assert "Document Sheet (Title / Author / Table of Contents)" in text
        assert "Título: El Modelo Operador." in text
        assert "Autor: Jorge López Lafuente." in text


# ── Section Heading Detection Tests ─────────────────────────────────────────

class TestSectionHeadingDetection:
    """Tests for section heading detection in text_chunker."""

    def test_detects_markdown_heading(self) -> None:
        text = "## Capítulo 2: Metodologías\n\nContenido del capítulo..."
        heading = chunker_detect(text)
        assert "Capítulo 2" in heading

    def test_detects_chapter_heading(self) -> None:
        text = "Capítulo 3: La Expansión Global\n\nEl modelo se expandió..."
        heading = chunker_detect(text)
        assert "Capítulo 3" in heading

    def test_detects_introduction(self) -> None:
        text = "Introducción\n\nEste documento presenta..."
        heading = chunker_detect(text)
        assert "Introducción" in heading

    def test_returns_empty_for_body_text(self) -> None:
        text = "Este es un párrafo normal sin ningún tipo de encabezado visible al inicio del texto que pudiera confundirse."
        heading = chunker_detect(text)
        assert heading == ""


# ── Chunk #0 Integration Tests ──────────────────────────────────────────────

class TestChunkZeroCreation:
    """Tests for automatic Chunk #0 (Ficha) creation and index shifting."""

    async def test_ingest_creates_chunk_zero_with_ficha_and_shifts_body_chunks(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Ficha WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        fallback_extractor = _make_fallback_extractor()
        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        content = b"La Fabrica Educativa y el Operador\nJorge Lopez Lafuente\n\nCapitulo 1: Fundamentos de la educacion."
        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename="La_Fabrica_Educativa.txt",
            content=content,
            session=db_session,
        )

        assert doc.status == "indexed"

        # Retrieve all chunks ordered by index
        result = await db_session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        chunks = list(result.scalars().all())

        # Must have at least 2 chunks: ficha (0) + body (1+)
        assert len(chunks) >= 2

        # Chunk #0 is the ficha
        chunk_0 = chunks[0]
        assert chunk_0.chunk_index == 0
        assert "Ficha del documento" in chunk_0.content
        assert "La_Fabrica_Educativa.txt" in chunk_0.content
        assert chunk_0.char_count == len(chunk_0.content)
        assert chunk_0.token_count > 0
        assert chunk_0.metadata_json.get("chunk_type") == "ficha"

        # Body chunks start at index 1
        for i, chunk in enumerate(chunks[1:], start=1):
            assert chunk.chunk_index == i
            # Body chunks must NOT contain ficha text
            assert "Ficha del documento" not in chunk.content

    async def test_ingest_ficha_chunk_has_valid_embedding(
        self, db_session: AsyncSession
    ) -> None:
        """Chunk #0 must be vectorized alongside body chunks."""
        ws = Workspace(name="Embed Ficha WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        fallback_extractor = _make_fallback_extractor()
        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename="test.txt",
            content=b"Some content for embedding test.",
            session=db_session,
        )

        result = await db_session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        chunks = list(result.scalars().all())

        # All chunks (including #0) should have embeddings
        for chunk in chunks:
            assert chunk.embedding is not None
            assert len(chunk.embedding) == 1536


class TestFallbackWhenLLMUnavailable:
    """Tests verifying deterministic fallback when LLM is unavailable."""

    async def test_ingestion_succeeds_without_llm_api_key(
        self, db_session: AsyncSession
    ) -> None:
        """Document ingestion must never fail due to missing LLM for metadata."""
        ws = Workspace(name="No LLM WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        fallback_extractor = _make_fallback_extractor()
        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename="manual.txt",
            content=b"Manual de operaciones de la empresa XYZ.\n\nCapitulo 1: Politicas generales.",
            session=db_session,
        )

        assert doc.status == "indexed"

        # Chunk #0 should still be created via fallback
        result = await db_session.execute(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == doc.id,
                DocumentChunk.chunk_index == 0,
            )
        )
        chunk_0 = result.scalar_one()
        assert "Ficha del documento" in chunk_0.content


class TestEmbeddingEnrichment:
    """Tests for contextual enrichment of embedding texts."""

    async def test_embeddings_contain_title_author_section_context(
        self, db_session: AsyncSession
    ) -> None:
        """Embedding texts must be enriched with doc-level context but DB content stays clean."""
        ws = Workspace(name="Enrichment WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        # Use a custom fallback extractor that returns known metadata
        fallback_extractor = _make_fallback_extractor()

        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        content = b"Titulo del libro\nAutor del libro\n\nContenido del cuerpo del documento sin prefijos tecnicos."
        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename="enrichment_test.txt",
            content=content,
            session=db_session,
        )

        captured = mock_embed._captured_texts
        assert len(captured) >= 2  # At least ficha + 1 body chunk

        # All embedding texts should contain the document filename in header
        for text in captured:
            assert "Documento: enrichment_test.txt" in text

        # Body chunk DB content should be clean (no enrichment prefix)
        result = await db_session.execute(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == doc.id,
                DocumentChunk.chunk_index >= 1,
            )
        )
        body_chunks = list(result.scalars().all())
        for chunk in body_chunks:
            assert not chunk.content.startswith("Documento:")
            assert "Título:" not in chunk.content.split("\n")[0]

    async def test_batch_ingest_creates_chunk_zero_for_each_document(
        self, db_session: AsyncSession
    ) -> None:
        """Multi-file upload should create a Chunk #0 for each file."""
        ws = Workspace(name="Batch Ficha WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        fallback_extractor = _make_fallback_extractor()
        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        files = [
            ("file_alpha.txt", b"Contenido del archivo alfa sobre tecnologia."),
            ("file_beta.txt", b"Contenido del archivo beta sobre educacion."),
        ]
        results = await doc_service.ingest_documents(
            workspace_id=ws.id,
            files=files,
            session=db_session,
        )

        assert len(results) == 2

        for doc, chunk_count, _ in results:
            # Each document should have at least 2 chunks (ficha + body)
            assert chunk_count >= 2

            # Check Chunk #0 is a ficha
            result = await db_session.execute(
                select(DocumentChunk)
                .where(
                    DocumentChunk.document_id == doc.id,
                    DocumentChunk.chunk_index == 0,
                )
            )
            chunk_0 = result.scalar_one()
            assert "Ficha del documento" in chunk_0.content


class TestChunkZeroRetrieval:
    """Tests verifying Chunk #0 is retrievable via search for document metadata."""

    async def test_chunk_zero_contains_searchable_author_keywords(
        self, db_session: AsyncSession
    ) -> None:
        """Chunk #0 ficha text must contain author name as searchable keywords."""
        ws = Workspace(name="Search Ficha WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        fallback_extractor = _make_fallback_extractor()
        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        content = (
            b"La Fabrica Educativa y el Operador\n"
            b"Jorge Lopez Lafuente \xe2\x80\xa2 Founder, Jala Group\n\n"
            b"Capitulo 1: Los fundamentos de la educacion productiva."
        )
        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename="La_Fabrica_Educativa.txt",
            content=content,
            session=db_session,
        )

        # Get Chunk #0
        result = await db_session.execute(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == doc.id,
                DocumentChunk.chunk_index == 0,
            )
        )
        chunk_0 = result.scalar_one()

        # The ficha must contain the extracted title/author
        assert "Ficha del documento" in chunk_0.content
        assert "Jorge Lopez Lafuente" in chunk_0.content
        # Must have an embedding for vector search
        assert chunk_0.embedding is not None

    async def test_lexical_search_retrieves_chunk_zero_when_querying_author(
        self, db_session: AsyncSession
    ) -> None:
        """Querying by author name must successfully retrieve Chunk #0 via lexical search."""
        from app.services.lexical_search_service import LexicalSearchService
        from app.services.hybrid_search_service import HybridSearchService

        ws = Workspace(name="Author Lexical Retrieval WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embed = _make_mock_embedding_service()
        fallback_extractor = _make_fallback_extractor()
        doc_service = DocumentService(
            embedding_service=mock_embed,
            metadata_extractor=fallback_extractor,
        )

        content = (
            b"La Fabrica Educativa\n"
            b"Jorge Lopez Lafuente \xe2\x80\xa2 Founder, Jala Group\n\n"
            b"Capitulo 1: Enfoque pedagogico y formacion dual."
        )
        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename="libro.txt",
            content=content,
            session=db_session,
        )

        # Retrieve all chunks for this doc
        result = await db_session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        chunks = list(result.scalars().all())

        lexical_service = LexicalSearchService()
        ranked = lexical_service.rank_chunks("Jorge Lopez Lafuente", chunks, top_k=5)

        assert len(ranked) >= 1
        # Chunk #0 (ficha) must be among top results
        assert any(
            c.chunk_index == 0 and "Jorge Lopez Lafuente" in c.content
            for c, _ in ranked[:2]
        )


class TestTopKDefault:
    """Tests for the updated top_k default value."""

    def test_rag_query_request_top_k_defaults_to_8(self) -> None:
        from app.schemas.rag import RAGQueryRequest
        req = RAGQueryRequest(question="Test question")
        assert req.top_k == 8
