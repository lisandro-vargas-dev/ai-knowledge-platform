"""Integration tests for workspace vector similarity search (Milestone 6)."""

from __future__ import annotations

import uuid
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.vector_search_service import VectorSearchService

pytestmark = pytest.mark.anyio


class TestVectorSearchAPI:
    """Integration tests for POST /workspaces/{workspace_id}/search."""

    async def test_search_similar_chunks_ordered_by_score(
        self, async_client: AsyncClient
    ) -> None:
        # Create workspace
        ws_res = await async_client.post("/workspaces", json={"name": "AI Research WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        # Upload two documents
        doc1_content = (
            "Deep learning neural networks and gradient descent optimization algorithms. "
            "Transformers use self-attention mechanisms for language understanding."
        ).encode("utf-8")
        doc2_content = (
            "Baking sourdough bread requires flour, water, salt, and wild fermentation. "
            "Kneading dough develops the gluten matrix for an airy crumb."
        ).encode("utf-8")

        res1 = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("neural_networks.txt", doc1_content, "text/plain")},
        )
        assert res1.status_code == 201
        doc1_id = res1.json()["id"]

        res2 = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("sourdough_guide.txt", doc2_content, "text/plain")},
        )
        assert res2.status_code == 201

        # Search query related to AI / neural networks
        search_payload = {
            "query": "Deep learning neural networks and transformers",
            "top_k": 5,
            "score_threshold": 0.0,
        }
        search_res = await async_client.post(
            f"/workspaces/{workspace_id}/search",
            json=search_payload,
        )
        assert search_res.status_code == 200
        data = search_res.json()

        assert data["workspace_id"] == workspace_id
        assert data["query"] == "Deep learning neural networks and transformers"
        assert data["total_results"] >= 1
        assert len(data["results"]) >= 1

        # Check fields of top result
        top_match = data["results"][0]
        assert "chunk_id" in top_match
        assert top_match["document_id"] == doc1_id
        assert top_match["document_name"] == "neural_networks.txt"
        assert "similarity_score" in top_match
        assert 0.0 <= top_match["similarity_score"] <= 1.0
        assert top_match["chunk_index"] >= 0

        # Verify results are ordered descending by similarity score
        scores = [item["similarity_score"] for item in data["results"]]
        assert scores == sorted(scores, reverse=True)

    async def test_strict_workspace_isolation(
        self, async_client: AsyncClient
    ) -> None:
        # Create two distinct workspaces
        ws_a = await async_client.post("/workspaces", json={"name": "Workspace Alpha"})
        ws_b = await async_client.post("/workspaces", json={"name": "Workspace Beta"})
        ws_a_id = ws_a.json()["id"]
        ws_b_id = ws_b.json()["id"]

        # Upload documents with identical content to both workspaces
        content = b"Confidential financial statement and quarterly earnings report."
        res_a = await async_client.post(
            f"/workspaces/{ws_a_id}/documents/upload",
            files={"file": ("report_alpha.txt", content, "text/plain")},
        )
        res_b = await async_client.post(
            f"/workspaces/{ws_b_id}/documents/upload",
            files={"file": ("report_beta.txt", content, "text/plain")},
        )
        doc_a_id = res_a.json()["id"]
        doc_b_id = res_b.json()["id"]

        # Search in Workspace Alpha only
        search_res = await async_client.post(
            f"/workspaces/{ws_a_id}/search",
            json={"query": "financial statement earnings", "top_k": 10},
        )
        assert search_res.status_code == 200
        data = search_res.json()

        assert data["workspace_id"] == ws_a_id
        doc_ids = {item["document_id"] for item in data["results"]}
        assert doc_a_id in doc_ids
        assert doc_b_id not in doc_ids
        for item in data["results"]:
            assert item["document_name"] == "report_alpha.txt"

    async def test_score_threshold_filtering(
        self, async_client: AsyncClient
    ) -> None:
        ws = await async_client.post("/workspaces", json={"name": "Threshold WS"})
        ws_id = ws.json()["id"]

        content = b"Database indexing techniques and B-Tree algorithms."
        await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("db.txt", content, "text/plain")},
        )

        # Search with an impossible threshold 1.0 (exact identical query may match 1.0, but 0.99999 ensures filtering)
        high_threshold_res = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "Cooking pasta and baking pizza", "score_threshold": 0.99999},
        )
        assert high_threshold_res.status_code == 200
        data = high_threshold_res.json()
        assert data["total_results"] == 0
        assert len(data["results"]) == 0

    async def test_top_k_limits_results(
        self, async_client: AsyncClient
    ) -> None:
        ws = await async_client.post("/workspaces", json={"name": "TopK WS"})
        ws_id = ws.json()["id"]

        # Create multi-section text that produces multiple chunks
        paragraphs = "\n\n".join([f"Paragraph {i}: Detailed explanation of system design." for i in range(15)])
        await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("system_design.txt", paragraphs.encode("utf-8"), "text/plain")},
        )

        # Search with top_k = 2
        res = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "system design explanation", "top_k": 2},
        )
        assert res.status_code == 200
        data = res.json()
        assert len(data["results"]) <= 2
        assert data["total_results"] <= 2

    async def test_search_nonexistent_workspace_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        random_id = str(uuid.uuid4())
        res = await async_client.post(
            f"/workspaces/{random_id}/search",
            json={"query": "Any query"},
        )
        assert res.status_code == 404
        assert f"Workspace '{random_id}' not found" in res.json()["detail"]

    async def test_search_validation_errors(
        self, async_client: AsyncClient
    ) -> None:
        ws = await async_client.post("/workspaces", json={"name": "Validation WS"})
        ws_id = ws.json()["id"]

        # Empty query
        res1 = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": ""},
        )
        assert res1.status_code == 422

        # top_k < 1
        res2 = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "valid query", "top_k": 0},
        )
        assert res2.status_code == 422

        # top_k > 50
        res3 = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "valid query", "top_k": 51},
        )
        assert res3.status_code == 422

        # score_threshold < 0.0
        res4 = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "valid query", "score_threshold": -0.1},
        )
        assert res4.status_code == 422

        # score_threshold > 1.0
        res5 = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "valid query", "score_threshold": 1.1},
        )
        assert res5.status_code == 422

    async def test_unindexed_documents_excluded_from_search(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        ws = await async_client.post("/workspaces", json={"name": "Status WS"})
        ws_id = ws.json()["id"]

        # Upload document
        up_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("failing_doc.txt", b"Secret data inside chunk.", "text/plain")},
        )
        assert up_res.status_code == 201
        doc_id = uuid.UUID(up_res.json()["id"])

        # Manually alter document status to 'failed'
        db_doc = await db_session.get(Document, doc_id)
        assert db_doc is not None
        db_doc.status = "failed"
        await db_session.commit()

        # Search should not return chunks from 'failed' documents
        search_res = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "Secret data"},
        )
        assert search_res.status_code == 200
        data = search_res.json()
        assert data["total_results"] == 0
        assert len(data["results"]) == 0

    async def test_null_malformed_embeddings_and_whitespace_query_handled_safely(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Vector Edge Cases WS")
        db_session.add(ws)
        await db_session.flush()

        doc = Document(
            workspace_id=ws.id,
            filename="edges.txt",
            file_type="txt",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        db_session.add_all(
            [
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=0,
                    content="Null embedding chunk.",
                    char_count=21,
                    token_count=3,
                    embedding=None,
                ),
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=1,
                    content="Empty list embedding chunk.",
                    char_count=27,
                    token_count=4,
                    embedding=[],
                ),
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=2,
                    content="Mismatched dimension embedding chunk.",
                    char_count=37,
                    token_count=4,
                    embedding=[1.0, 0.0, 0.0],
                ),
            ]
        )
        await db_session.commit()

        service = VectorSearchService()
        assert await service.similarity_search(db_session, ws.id, "   \n\t  ") == []
        assert await service.similarity_search(db_session, ws.id, "embedding", top_k=0) == []
        assert await service.similarity_search(db_session, ws.id, "embedding", top_k=5) == []

    async def test_postgres_hnsw_overfetch_and_selective_workspace_exact_fallback(
        self,
    ) -> None:
        """On PostgreSQL, small workspaces starved by global HNSW fall back to exact workspace scan."""
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        ws_id = uuid.uuid4()
        doc_id = uuid.uuid4()
        chunk_id = uuid.uuid4()

        mock_bind = MagicMock()
        mock_bind.dialect.name = "postgresql"

        # 1) HNSW query returns empty (starved by other tenants), 2) ws_count = 3, 3) exact scan returns 1 row
        hnsw_result = MagicMock()
        hnsw_result.all.return_value = []

        count_result = MagicMock()
        count_result.scalar_one.return_value = 3

        exact_row = SimpleNamespace(
            chunk_id=chunk_id,
            document_id=doc_id,
            document_name="small_tenant.pdf",
            content="Relevant small workspace chunk",
            similarity_score=0.89,
            chunk_index=1,
            metadata_json={"page_number": 2},
        )
        exact_result = MagicMock()
        exact_result.all.return_value = [exact_row]

        mock_session = AsyncMock(spec=AsyncSession)
        mock_session.get.return_value = Workspace(id=ws_id, name="Small Tenant WS")
        mock_session.get_bind.return_value = mock_bind
        mock_session.execute = AsyncMock(side_effect=[hnsw_result, count_result, exact_result])

        service = VectorSearchService()
        results = await service.similarity_search(
            mock_session, ws_id, "Relevant query", top_k=5, score_threshold=0.1
        )

        assert len(results) == 1
        assert results[0].chunk_id == chunk_id
        assert results[0].document_name == "small_tenant.pdf"
        assert results[0].similarity_score == pytest.approx(0.89)
        assert mock_session.execute.await_count == 3
        from sqlalchemy.dialects import postgresql

        first_compiled = mock_session.execute.await_args_list[0].args[0].compile(
            dialect=postgresql.dialect()
        )
        assert "limit" in str(first_compiled).lower()
        assert 50 in first_compiled.params.values()
