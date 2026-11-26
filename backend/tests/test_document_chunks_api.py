"""Integration and unit tests for Milestone 11 document management & chunk inspection APIs."""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy import func, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.routers.documents import MAX_UPLOAD_SIZE_BYTES
from app.services.document_service import DocumentService

pytestmark = pytest.mark.anyio


class TestDocumentChunkInspectionAPI:
    """Tests for GET /documents/{document_id}/chunks and metadata projection."""

    async def test_get_document_chunks_returns_paginated_chunks_without_embedding(
        self, async_client: AsyncClient, db_session: AsyncSession, test_user: User
    ) -> None:
        ws = Workspace(name="Chunk Inspector WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = Document(
            workspace_id=ws.id,
            filename="manual.md",
            file_type="md",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        chunks = [
            DocumentChunk(
                document_id=doc.id,
                chunk_index=idx,
                content=f"Chunk body number {idx} for inspection.",
                char_count=len(f"Chunk body number {idx} for inspection."),
                token_count=6,
                embedding=[0.25] * 1536 if idx % 2 == 0 else None,
            )
            for idx in range(5)
        ]
        db_session.add_all(chunks)
        await db_session.commit()

        # Page 1: limit=2, offset=0
        res1 = await async_client.get(
            f"/documents/{doc.id}/chunks",
            params={"limit": 2, "offset": 0},
        )
        assert res1.status_code == 200
        data1 = res1.json()
        assert data1["document_id"] == str(doc.id)
        assert data1["filename"] == "manual.md"
        assert data1["total_chunks"] == 5
        assert data1["limit"] == 2
        assert data1["offset"] == 0
        assert len(data1["chunks"]) == 2
        assert [c["chunk_index"] for c in data1["chunks"]] == [0, 1]
        assert data1["chunks"][0]["has_embedding"] is True
        assert data1["chunks"][1]["has_embedding"] is False
        assert data1["chunks"][0]["character_count"] == len(
            "Chunk body number 0 for inspection."
        )
        assert "embedding" not in data1["chunks"][0]

        # Page 2: limit=2, offset=2
        res2 = await async_client.get(
            f"/documents/{doc.id}/chunks",
            params={"limit": 2, "offset": 2},
        )
        assert res2.status_code == 200
        data2 = res2.json()
        assert data2["total_chunks"] == 5
        assert [c["chunk_index"] for c in data2["chunks"]] == [2, 3]

        # Page 3: limit=2, offset=4
        res3 = await async_client.get(
            f"/documents/{doc.id}/chunks",
            params={"limit": 2, "offset": 4},
        )
        assert res3.status_code == 200
        assert [c["chunk_index"] for c in res3.json()["chunks"]] == [4]

    async def test_get_document_chunks_not_found_and_validation(
        self, async_client: AsyncClient
    ) -> None:
        missing_id = uuid.uuid4()
        res_404 = await async_client.get(f"/documents/{missing_id}/chunks")
        assert res_404.status_code == 404

        res_bad_limit = await async_client.get(
            f"/documents/{missing_id}/chunks",
            params={"limit": 500},
        )
        assert res_bad_limit.status_code == 422

        res_bad_offset = await async_client.get(
            f"/documents/{missing_id}/chunks",
            params={"offset": -1},
        )
        assert res_bad_offset.status_code == 422

    async def test_get_document_chunks_defers_embedding_column(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Defer Projection WS")
        db_session.add(ws)
        await db_session.flush()

        doc = Document(
            workspace_id=ws.id,
            filename="vectors.txt",
            file_type="txt",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()
        doc_id = doc.id

        chunk = DocumentChunk(
            document_id=doc_id,
            chunk_index=0,
            content="Embedding vector should remain deferred on inspection.",
            char_count=52,
            token_count=7,
            embedding=[0.1] * 1536,
        )
        db_session.add(chunk)
        await db_session.commit()
        db_session.expire_all()

        service = DocumentService()
        stmt = service._build_document_chunks_stmt(doc_id, limit=10, offset=0)
        compiled_sql = str(stmt.compile()).lower()
        # Only boolean check `is not null` is projected, not the raw embedding column
        select_clause = compiled_sql.split(" from ")[0]
        assert "document_chunks.embedding," not in select_clause
        assert "is not null" in select_clause

        rows = (await db_session.execute(stmt)).all()
        assert len(rows) == 1
        orm_chunk, has_embedding = rows[0]
        assert bool(has_embedding) is True
        assert "embedding" in inspect(orm_chunk).unloaded

        response = await service.get_document_chunks(db=db_session, document_id=doc_id)
        assert response.total_chunks == 1
        assert response.chunks[0].has_embedding is True

    async def test_workspace_ownership_query_param_validates_membership(
        self, async_client: AsyncClient
    ) -> None:
        ws_a = (await async_client.post("/workspaces", json={"name": "WS A"})).json()
        ws_b = (await async_client.post("/workspaces", json={"name": "WS B"})).json()

        up_res = await async_client.post(
            f"/workspaces/{ws_a['id']}/documents/upload",
            files={"file": ("owned.txt", b"Owned by workspace A.", "text/plain")},
        )
        assert up_res.status_code == 201
        doc_id = up_res.json()["id"]

        ok_res = await async_client.get(
            f"/documents/{doc_id}/chunks",
            params={"workspace_id": ws_a["id"]},
        )
        assert ok_res.status_code == 200

        wrong_ws_res = await async_client.get(
            f"/documents/{doc_id}/chunks",
            params={"workspace_id": ws_b["id"]},
        )
        assert wrong_ws_res.status_code == 404


class TestMultiFileUploadMetadataAndCascadeDelete:
    """Tests for multi-file upload, calculated document metadata, and cascade deletion."""

    async def test_multi_file_upload_and_list_calculated_metadata(
        self, async_client: AsyncClient
    ) -> None:
        ws = (await async_client.post("/workspaces", json={"name": "Batch Upload WS"})).json()
        ws_id = ws["id"]

        res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files=[
                ("files", ("alpha.txt", b"Alpha plain text content.", "text/plain")),
                ("files", ("beta.md", b"# Beta Heading\n\nMarkdown body.", "text/markdown")),
            ],
        )
        assert res.status_code == 201
        uploaded = res.json()
        assert isinstance(uploaded, list)
        assert len(uploaded) == 2
        assert uploaded[0]["filename"] == "alpha.txt"
        assert uploaded[0]["content_type"] == "text/plain"
        assert uploaded[0]["chunk_count"] >= 1
        assert uploaded[0]["file_size_bytes"] > 0

        assert uploaded[1]["filename"] == "beta.md"
        assert uploaded[1]["content_type"] == "text/markdown"
        assert uploaded[1]["chunk_count"] >= 1

        list_res = await async_client.get(f"/workspaces/{ws_id}/documents")
        assert list_res.status_code == 200
        listed_items = list_res.json()["items"]
        assert len(listed_items) == 2
        for item in listed_items:
            assert item["chunk_count"] >= 1
            assert item["file_size_bytes"] > 0
            assert item["content_type"] in {"text/plain", "text/markdown"}

    async def test_upload_rejects_oversized_and_invalid_mime_in_batch(
        self, async_client: AsyncClient
    ) -> None:
        ws = (await async_client.post("/workspaces", json={"name": "Batch Validation WS"})).json()
        ws_id = ws["id"]

        bad_mime = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files=[("files", ("fake.pdf", b"%PDF-1.4", "image/png"))],
        )
        assert bad_mime.status_code == 422

        oversized = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files=[("files", ("huge.txt", b"x" * (MAX_UPLOAD_SIZE_BYTES + 1), "text/plain"))],
        )
        assert oversized.status_code == 413

    async def test_delete_document_cascades_chunks_and_inspector_returns_404(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        ws = (await async_client.post("/workspaces", json={"name": "Cascade Delete WS"})).json()
        ws_id = ws["id"]

        up_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("to_delete.txt", b"Paragraph one.\n\nParagraph two.", "text/plain")},
        )
        assert up_res.status_code == 201
        doc_id_str = up_res.json()["id"]
        doc_id = uuid.UUID(doc_id_str)

        chunks_before = await async_client.get(f"/documents/{doc_id_str}/chunks")
        assert chunks_before.status_code == 200
        assert chunks_before.json()["total_chunks"] >= 1

        del_res = await async_client.delete(
            f"/workspaces/{ws_id}/documents/{doc_id_str}"
        )
        assert del_res.status_code == 204

        chunks_after = await async_client.get(f"/documents/{doc_id_str}/chunks")
        assert chunks_after.status_code == 404

        db_session.expire_all()
        assert await db_session.get(Document, doc_id) is None
        remaining_chunks = (
            await db_session.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == doc_id
                )
            )
        ).scalar_one()
        assert remaining_chunks == 0
