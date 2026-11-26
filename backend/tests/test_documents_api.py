"""Integration tests for Document ingestion and management REST endpoints."""

from __future__ import annotations

import io
import uuid
from unittest.mock import AsyncMock, MagicMock
import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.exceptions import LLMTimeoutError
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.routers.documents import MAX_UPLOAD_SIZE_BYTES
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from tests.test_text_extractor import _make_sample_pdf

pytestmark = pytest.mark.anyio


class TestDocumentUploadAndIngestion:
    """Tests for POST /workspaces/{workspace_id}/documents/upload."""

    async def test_upload_txt_document_success(self, async_client: AsyncClient) -> None:
        # Create workspace
        ws_res = await async_client.post("/workspaces", json={"name": "Ingestion WS"})
        workspace_id = ws_res.json()["id"]

        # Upload TXT file
        content = b"FastAPI provides fast, modern, typed Python API development."
        files = {"file": ("guide.txt", content, "text/plain")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )

        assert res.status_code == 201
        data = res.json()
        assert data["filename"] == "guide.txt"
        assert data["file_type"] == "txt"
        assert data["status"] == "indexed"
        assert data["error_message"] is None
        assert "id" in data

    async def test_upload_markdown_document_success(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "MD Workspace"})
        workspace_id = ws_res.json()["id"]

        content = b"# Architecture\n\nModular design with SQLite and PostgreSQL."
        files = {"file": ("architecture.md", content, "text/markdown")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )

        assert res.status_code == 201
        data = res.json()
        assert data["filename"] == "architecture.md"
        assert data["file_type"] == "md"
        assert data["status"] == "indexed"

    async def test_upload_pdf_document_success(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "PDF Workspace"})
        workspace_id = ws_res.json()["id"]

        pdf_bytes = _make_sample_pdf("Extracted from valid PDF in test")
        files = {"file": ("manual.pdf", pdf_bytes, "application/pdf")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )

        assert res.status_code == 201
        data = res.json()
        assert data["filename"] == "manual.pdf"
        assert data["file_type"] == "pdf"
        assert data["status"] == "indexed"

    async def test_upload_unsupported_file_type_rejected(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Test WS"})
        workspace_id = ws_res.json()["id"]

        files = {"file": ("malware.exe", b"binary executable", "application/octet-stream")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )
        assert res.status_code == 422
        assert "unsupported file type" in res.json()["detail"].lower()

    async def test_upload_to_nonexistent_workspace_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        random_id = str(uuid.uuid4())
        files = {"file": ("doc.txt", b"Hello text", "text/plain")}
        res = await async_client.post(
            f"/workspaces/{random_id}/documents/upload", files=files
        )
        assert res.status_code == 404

    async def test_upload_empty_document_rejected(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Empty WS"})
        workspace_id = ws_res.json()["id"]

        files = {"file": ("empty.txt", b"", "text/plain")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )
        assert res.status_code == 422

    async def test_upload_oversized_file_rejected_with_413(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Large File WS"})
        workspace_id = ws_res.json()["id"]

        oversized_payload = b"a" * (MAX_UPLOAD_SIZE_BYTES + 1)
        files = {"file": ("huge.txt", oversized_payload, "text/plain")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )
        assert res.status_code == 413
        assert "exceeds" in res.json()["detail"].lower()

    async def test_upload_embedding_failure_returns_502_and_marks_failed(
        self,
        async_client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Embed Fail WS"})
        workspace_id = ws_res.json()["id"]

        async def _failing_embeddings(
            self: EmbeddingService, texts: list[str], *, model: str | None = None
        ) -> list[list[float]]:
            raise LLMTimeoutError("Embedding service timed out")

        monkeypatch.setattr(
            EmbeddingService, "generate_embeddings", _failing_embeddings
        )

        files = {"file": ("broken.txt", b"Valid document content.", "text/plain")}
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )
        assert res.status_code == 502
        assert "Document chunk embedding generation failed" in res.json()["detail"]

        # Verify document persisted with failed status and error message
        list_res = await async_client.get(f"/workspaces/{workspace_id}/documents")
        assert list_res.status_code == 200
        items = list_res.json()["items"]
        assert len(items) == 1
        doc_id_str = items[0]["id"]
        assert items[0]["filename"] == "broken.txt"
        assert items[0]["status"] == "failed"
        assert "Embedding service timed out" in items[0]["error_message"]

        # Verify zero orphan chunks were persisted via API and DB
        detail_res = await async_client.get(
            f"/workspaces/{workspace_id}/documents/{doc_id_str}"
        )
        assert detail_res.status_code == 200
        assert detail_res.json()["chunk_count"] == 0

        chunks_res = await async_client.get(
            f"/workspaces/{workspace_id}/documents/{doc_id_str}/chunks"
        )
        assert chunks_res.status_code == 200
        assert chunks_res.json()["total"] == 0
        assert chunks_res.json()["items"] == []

        db_session.expire_all()
        db_chunk_count = (
            await db_session.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == uuid.UUID(doc_id_str)
                )
            )
        ).scalar_one()
        assert db_chunk_count == 0

    async def test_upload_corrupted_pdf_returns_422_without_orphan_records(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Corrupt PDF WS"})
        workspace_id = ws_res.json()["id"]

        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("corrupt.pdf", b"%PDF-1.4\nnot-a-valid-pdf", "application/pdf")},
        )
        assert res.status_code == 422
        assert "corrupted" in res.json()["detail"].lower()

        db_session.expire_all()
        doc_count = (
            await db_session.execute(
                select(func.count(Document.id)).where(
                    Document.workspace_id == uuid.UUID(workspace_id)
                )
            )
        ).scalar_one()
        assert doc_count == 0

    async def test_upload_non_utf8_text_file_succeeds_resiliently(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Non-UTF8 WS"})
        workspace_id = ws_res.json()["id"]

        payload = b"Knowledge base line\n\xff\xfeMalformed bytes\x00clean suffix"
        res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("non_utf8.txt", payload, "text/plain")},
        )
        assert res.status_code == 201
        data = res.json()
        assert data["status"] == "indexed"
        assert data["chunk_count"] >= 1

    async def test_multifile_upload_failure_leaves_zero_orphan_records(
        self,
        async_client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Batch Atomicity WS"})
        workspace_id = ws_res.json()["id"]
        ws_uuid = uuid.UUID(workspace_id)

        # Case 1: valid file + empty file -> 422, zero records created
        res_empty = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files=[
                ("files", ("good.txt", b"Valid content for batch.", "text/plain")),
                ("files", ("empty.txt", b"", "text/plain")),
            ],
        )
        assert res_empty.status_code == 422

        # Case 2: valid file + corrupted PDF -> 422, zero records created
        res_corrupt = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files=[
                ("files", ("good.txt", b"Valid content for batch.", "text/plain")),
                ("files", ("bad.pdf", b"%PDF-1.4\nbroken", "application/pdf")),
            ],
        )
        assert res_corrupt.status_code == 422

        # Case 3: embedding error on second file in batch -> 502, zero partial or un-chunked records
        call_count = 0
        orig_generate = EmbeddingService.generate_embeddings

        async def _fail_on_second(
            self: EmbeddingService, texts: list[str], *, model: str | None = None
        ) -> list[list[float]]:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                raise LLMTimeoutError("Simulated batch embedding timeout on second file")
            return await orig_generate(self, texts, model=model)

        monkeypatch.setattr(EmbeddingService, "generate_embeddings", _fail_on_second)
        res_embed_fail = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files=[
                ("files", ("first.txt", b"First valid batch document.", "text/plain")),
                ("files", ("second.txt", b"Second batch document failing embed.", "text/plain")),
            ],
        )
        assert res_embed_fail.status_code == 502

        db_session.expire_all()
        remaining_docs = (
            await db_session.execute(
                select(func.count(Document.id)).where(Document.workspace_id == ws_uuid)
            )
        ).scalar_one()
        remaining_chunks = (await db_session.execute(select(func.count(DocumentChunk.id)))).scalar_one()
        assert remaining_docs == 0
        assert remaining_chunks == 0

    async def test_upload_duplicate_hash_returns_409_and_supports_on_duplicate_replace(
        self,
        async_client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws1 = (await async_client.post("/workspaces", json={"name": "Dedup WS 1"})).json()["id"]
        ws2 = (await async_client.post("/workspaces", json={"name": "Dedup WS 2"})).json()["id"]

        payload = b"Unique document content for SHA-256 deduplication test."
        first_res = await async_client.post(
            f"/workspaces/{ws1}/documents/upload",
            files={"file": ("original.txt", payload, "text/plain")},
        )
        assert first_res.status_code == 201
        first_doc = first_res.json()
        assert first_doc["content_hash"]

        # Duplicate content in same workspace returns 409 Conflict with existing metadata
        dup_res = await async_client.post(
            f"/workspaces/{ws1}/documents/upload",
            files={"file": ("renamed_copy.txt", payload, "text/plain")},
        )
        assert dup_res.status_code == 409
        dup_detail = dup_res.json()["detail"]
        assert dup_detail["existing_document_id"] == first_doc["id"]
        assert dup_detail["filename"] == "original.txt"

        # Same content in a different workspace is permitted
        other_ws_res = await async_client.post(
            f"/workspaces/{ws2}/documents/upload",
            files={"file": ("copy_in_ws2.txt", payload, "text/plain")},
        )
        assert other_ws_res.status_code == 201

        # If on_duplicate=replace fails during embedding, original doc stays intact
        async def _failing_embed(self: EmbeddingService, texts: list[str], *, model: str | None = None):
            raise LLMTimeoutError("Transient embed failure")

        orig_embed = EmbeddingService.generate_embeddings
        monkeypatch.setattr(EmbeddingService, "generate_embeddings", _failing_embed)
        failed_replace = await async_client.post(
            f"/workspaces/{ws1}/documents/upload?on_duplicate=replace",
            files={"file": ("reindexed.txt", payload, "text/plain")},
        )
        assert failed_replace.status_code == 502
        still_present = await async_client.get(f"/workspaces/{ws1}/documents/{first_doc['id']}")
        assert still_present.status_code == 200

        # Succeeding on_duplicate=replace atomically replaces prior document and chunks
        monkeypatch.setattr(EmbeddingService, "generate_embeddings", orig_embed)
        replace_res = await async_client.post(
            f"/workspaces/{ws1}/documents/upload?on_duplicate=replace",
            files={"file": ("reindexed.txt", payload, "text/plain")},
        )
        assert replace_res.status_code == 201
        replaced_doc = replace_res.json()
        assert replaced_doc["id"] != first_doc["id"]
        assert replaced_doc["filename"] == "reindexed.txt"

        old_lookup = await async_client.get(f"/workspaces/{ws1}/documents/{first_doc['id']}")
        assert old_lookup.status_code == 404
        ws1_docs = (await async_client.get(f"/workspaces/{ws1}/documents")).json()["items"]
        assert len(ws1_docs) == 1

    async def test_upload_sanitizes_filename_and_validates_length_and_pdf_magic_bytes(
        self, async_client: AsyncClient
    ) -> None:
        ws_id = (await async_client.post("/workspaces", json={"name": "Sanitize WS"})).json()["id"]

        # Path traversal is stripped to safe basename
        trav_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("../../etc/passwd_notes.txt", b"Safe content inside text file.", "text/plain")},
        )
        assert trav_res.status_code == 201
        assert trav_res.json()["filename"] == "passwd_notes.txt"

        # Filename exceeding 255 characters rejected with 422
        too_long = ("a" * 255) + ".txt"
        long_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": (too_long, b"Valid text.", "text/plain")},
        )
        assert long_res.status_code == 422
        assert "maximum length" in long_res.json()["detail"].lower()

        # Non-PDF bytes uploaded with .pdf extension rejected with 422 before PDF parser
        fake_pdf_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("fake.pdf", b"This is plain text pretending to be PDF", "application/pdf")},
        )
        assert fake_pdf_res.status_code == 422
        assert "%pdf-" in fake_pdf_res.json()["detail"].lower()

        # Image-only 0-text PDF rejected with clear 422
        import pypdf
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buf = io.BytesIO()
        writer.write(buf)
        scanned_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("scanned.pdf", buf.getvalue(), "application/pdf")},
        )
        assert scanned_res.status_code == 422
        assert "scanned or image-only" in scanned_res.json()["detail"].lower()


class TestDocumentRetrievalAndChunks:
    """Tests for document listing, details, and chunks endpoints."""

    async def test_list_and_get_document_details(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "List WS"})
        workspace_id = ws_res.json()["id"]

        # Upload two documents
        files1 = {"file": ("doc1.txt", b"Content of first document.", "text/plain")}
        files2 = {"file": ("doc2.txt", b"Content of second document.", "text/plain")}
        await async_client.post(f"/workspaces/{workspace_id}/documents/upload", files=files1)
        up_res2 = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files2
        )
        doc2_id = up_res2.json()["id"]

        # List documents
        list_res = await async_client.get(f"/workspaces/{workspace_id}/documents")
        assert list_res.status_code == 200
        data = list_res.json()
        assert data["total"] == 2
        assert len(data["items"]) == 2

        # Get specific document details
        detail_res = await async_client.get(
            f"/workspaces/{workspace_id}/documents/{doc2_id}"
        )
        assert detail_res.status_code == 200
        detail_data = detail_res.json()
        assert detail_data["id"] == doc2_id
        assert detail_data["chunk_count"] >= 1

    async def test_get_document_chunks(self, async_client: AsyncClient) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Chunks WS"})
        workspace_id = ws_res.json()["id"]

        text_content = (
            "Section 1: Foundations of scalable distributed storage.\n\n"
            "Section 2: High throughput stream processing pipelines.\n\n"
            "Section 3: Low latency indexing and vector search."
        ).encode("utf-8")
        files = {"file": ("data.txt", text_content, "text/plain")}
        up_res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )
        doc_id = up_res.json()["id"]

        chunks_res = await async_client.get(
            f"/workspaces/{workspace_id}/documents/{doc_id}/chunks"
        )
        assert chunks_res.status_code == 200
        chunks_data = chunks_res.json()
        assert chunks_data["total"] >= 1
        assert len(chunks_data["items"]) >= 1
        first_chunk = chunks_data["items"][0]
        assert first_chunk["document_id"] == doc_id
        assert first_chunk["chunk_index"] == 0
        assert first_chunk["char_count"] > 0
        assert first_chunk["token_count"] > 0

    async def test_get_nonexistent_document_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Lookup WS"})
        workspace_id = ws_res.json()["id"]
        random_doc_id = str(uuid.uuid4())

        res = await async_client.get(
            f"/workspaces/{workspace_id}/documents/{random_doc_id}"
        )
        assert res.status_code == 404


class TestDocumentCascadeDeletion:
    """Tests for document deletion and workspace cascade deletion."""

    async def test_delete_document_cascades_to_chunks(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Delete WS"})
        workspace_id = ws_res.json()["id"]

        files = {"file": ("delete_me.txt", b"Document content to delete", "text/plain")}
        up_res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload", files=files
        )
        doc_id_str = up_res.json()["id"]
        doc_id = uuid.UUID(doc_id_str)

        # Confirm chunks exist in DB
        db_session.expire_all()
        chunks_count_before = (
            await db_session.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == doc_id
                )
            )
        ).scalar_one()
        assert chunks_count_before >= 1

        # Delete document via API
        del_res = await async_client.delete(
            f"/workspaces/{workspace_id}/documents/{doc_id_str}"
        )
        assert del_res.status_code == 204

        # Verify document and chunks are deleted
        db_session.expire_all()
        doc_db = await db_session.get(Document, doc_id)
        assert doc_db is None

        chunks_count_after = (
            await db_session.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == doc_id
                )
            )
        ).scalar_one()
        assert chunks_count_after == 0

    async def test_delete_workspace_cascades_to_documents_and_chunks(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Parent WS"})
        workspace_id_str = ws_res.json()["id"]
        workspace_id = uuid.UUID(workspace_id_str)

        files = {"file": ("doc.txt", b"Will be deleted with workspace", "text/plain")}
        up_res = await async_client.post(
            f"/workspaces/{workspace_id_str}/documents/upload", files=files
        )
        doc_id = uuid.UUID(up_res.json()["id"])

        # Delete workspace
        del_res = await async_client.delete(f"/workspaces/{workspace_id_str}")
        assert del_res.status_code == 204

        # Verify both document and chunks are removed from DB
        db_session.expire_all()
        doc_db = await db_session.get(Document, doc_id)
        assert doc_db is None

        chunks_count = (
            await db_session.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == doc_id
                )
            )
        ).scalar_one()
        assert chunks_count == 0


class TestDocumentServiceEmbeddingEnrichment:
    """Validates contextual document header injection for embeddings while keeping DB content clean."""

    async def test_ingest_document_injects_document_prefix_to_embeddings_but_persists_clean_content(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Enrichment WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embedding_service = MagicMock(spec=EmbeddingService)
        captured_texts: list[str] = []

        async def fake_generate_embeddings(texts: list[str], **kwargs):
            captured_texts.extend(texts)
            return [[0.1] * 1536 for _ in texts]

        mock_embedding_service.generate_embeddings = AsyncMock(side_effect=fake_generate_embeddings)

        from app.services.metadata_extractor_service import MetadataExtractorService
        fallback_extractor = MetadataExtractorService()
        fallback_extractor._get_llm_client = lambda: None

        doc_service = DocumentService(
            embedding_service=mock_embedding_service,
            metadata_extractor=fallback_extractor,
        )

        content = b"Este es el contenido original del chunk sin prefijos."
        filename = "La_Fabrica_Educativa.txt"
        doc = await doc_service.ingest_document(
            workspace_id=ws.id,
            filename=filename,
            content=content,
            session=db_session,
        )

        assert doc.status == "indexed"

        # Now we have 2 chunks: Chunk #0 (ficha) + Chunk #1 (body)
        assert len(captured_texts) == 2

        # All embedding texts should contain the document filename prefix
        for text in captured_texts:
            assert f"Documento: {filename}" in text

        # Verify SQLite has clean body content without the prefix
        db_chunks = (
            await db_session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == doc.id)
                .order_by(DocumentChunk.chunk_index.asc())
            )
        ).scalars().all()

        assert len(db_chunks) == 2

        # Chunk #0 is the ficha
        assert db_chunks[0].chunk_index == 0
        assert "Ficha del documento" in db_chunks[0].content

        # Chunk #1 is the body — must be clean
        assert db_chunks[1].chunk_index == 1
        assert db_chunks[1].content == "Este es el contenido original del chunk sin prefijos."
        assert not db_chunks[1].content.startswith("Documento:")

    async def test_ingest_documents_batch_injects_document_prefix_to_embeddings_and_persists_clean(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Batch Enrichment WS")
        db_session.add(ws)
        await db_session.flush()

        mock_embedding_service = MagicMock(spec=EmbeddingService)
        captured_texts: list[str] = []

        async def fake_generate_embeddings(texts: list[str], **kwargs):
            captured_texts.extend(texts)
            return [[0.1] * 1536 for _ in texts]

        mock_embedding_service.generate_embeddings = AsyncMock(side_effect=fake_generate_embeddings)

        from app.services.metadata_extractor_service import MetadataExtractorService
        fallback_extractor = MetadataExtractorService()
        fallback_extractor._get_llm_client = lambda: None

        doc_service = DocumentService(
            embedding_service=mock_embedding_service,
            metadata_extractor=fallback_extractor,
        )

        files = [
            ("file_alpha.txt", b"Contenido de archivo alfa."),
            ("file_beta.txt", b"Contenido de archivo beta."),
        ]
        results = await doc_service.ingest_documents(
            workspace_id=ws.id,
            files=files,
            session=db_session,
        )

        assert len(results) == 2
        # Each file now generates 2 embedding texts (ficha + body)
        assert len(captured_texts) == 4

        # Each file's embedding texts should contain the filename
        file_alpha_texts = [t for t in captured_texts if "file_alpha.txt" in t]
        file_beta_texts = [t for t in captured_texts if "file_beta.txt" in t]
        assert len(file_alpha_texts) == 2
        assert len(file_beta_texts) == 2

        # Verify SQLite has clean body content for both
        for doc, _, _ in results:
            db_chunks = (
                await db_session.execute(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == doc.id)
                    .order_by(DocumentChunk.chunk_index.asc())
                )
            ).scalars().all()
            assert len(db_chunks) == 2  # ficha + body
            # Chunk #0 is ficha
            assert "Ficha del documento" in db_chunks[0].content
            # Chunk #1 is clean body
            assert not db_chunks[1].content.startswith("Documento:")
            assert not db_chunks[1].content.startswith("Ficha")
