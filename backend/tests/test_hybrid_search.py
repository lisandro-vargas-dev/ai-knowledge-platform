"""Unit and integration tests for HybridSearchService and /search search_mode support."""

from __future__ import annotations

from typing import Any
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.hybrid_search_service import HybridSearchService
from app.services.lexical_search_service import LexicalSearchService
from app.services.rerank_service import RerankService
from app.services.vector_search_service import SearchResult, VectorSearchService

pytestmark = pytest.mark.anyio


async def _seed_workspace_with_chunks(
    db_session: AsyncSession,
    texts: list[tuple[str, str]],
    owner_id: uuid.UUID | None = None,
) -> tuple[Workspace, list[DocumentChunk]]:
    """Persist a workspace, indexed documents, and chunks without external API calls."""
    ws = Workspace(name="Hybrid Test WS", owner_id=owner_id)
    db_session.add(ws)
    await db_session.flush()

    chunks: list[DocumentChunk] = []
    for idx, (filename, content) in enumerate(texts):
        doc = Document(
            workspace_id=ws.id,
            filename=filename,
            file_type="txt",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=idx,
            content=content,
            char_count=len(content),
            token_count=len(content.split()),
        )
        db_session.add(chunk)
        await db_session.flush()
        chunks.append(chunk)

    await db_session.commit()
    return ws, chunks


class TestHybridSearchServiceOrchestration:
    """Orchestration tests for HybridSearchService with mocked dense & lexical passes."""

    async def test_semantic_mode_delegates_solely_to_vector_search(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunks = await _seed_workspace_with_chunks(
            db_session,
            [("mars.txt", "Olympus Mons is a volcano on Mars.")],
        )
        chunk = chunks[0]

        mock_vector = MagicMock(spec=VectorSearchService)
        mock_vector.similarity_search = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_name="mars.txt",
                    content=chunk.content,
                    similarity_score=0.88,
                    chunk_index=0,
                )
            ]
        )
        mock_lexical = MagicMock(spec=LexicalSearchService)

        service = HybridSearchService(
            session=db_session,
            vector_search_service=mock_vector,
            lexical_search_service=mock_lexical,
            rerank_service=RerankService(),
        )

        results = await service.search(
            workspace_id=ws.id,
            query="Mars volcano",
            top_k=3,
            search_mode="semantic",
        )

        mock_vector.similarity_search.assert_awaited_once()
        mock_lexical.rank_chunks.assert_not_called()
        assert len(results) == 1
        assert results[0]["chunk_id"] == chunk.id
        assert results[0]["match_type"] == "semantic"
        assert results[0]["similarity_score"] == pytest.approx(0.88)
        assert results[0]["dense_rank"] == 1
        assert results[0]["lexical_rank"] is None

    async def test_lexical_mode_uses_bm25_and_skips_vector_search(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunks = await _seed_workspace_with_chunks(
            db_session,
            [
                ("errors.txt", "Error ERR_429_QUOTA occurs when upstream limits requests."),
                ("baking.txt", "Sourdough bread uses water, flour, and starter."),
            ],
        )

        mock_vector = MagicMock(spec=VectorSearchService)
        mock_vector.similarity_search = AsyncMock()

        service = HybridSearchService(
            session=db_session,
            vector_search_service=mock_vector,
            lexical_search_service=LexicalSearchService(),
            rerank_service=RerankService(),
        )

        results = await service.search(
            workspace_id=ws.id,
            query="ERR_429_QUOTA",
            top_k=5,
            search_mode="lexical",
        )

        mock_vector.similarity_search.assert_not_called()
        assert len(results) == 1
        assert results[0]["chunk_id"] == chunks[0].id
        assert results[0]["document_name"] == "errors.txt"
        assert results[0]["match_type"] == "lexical"
        assert results[0]["lexical_score"] > 0.0
        assert results[0]["lexical_rank"] == 1
        assert results[0]["dense_rank"] is None
        assert results[0]["similarity_score"] == pytest.approx(1.0)

    async def test_hybrid_mode_fuses_dense_and_lexical_with_double_candidate_pool(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunks = await _seed_workspace_with_chunks(
            db_session,
            [
                ("both.txt", "Hybrid search fuses pgvector similarity and BM25."),
                ("dense.txt", "Semantic embeddings capture conceptual meaning."),
                ("lexical.txt", "Exact token PGVECTOR_RRF_42 appears only here."),
            ],
        )
        c_both, c_dense, c_lexical = chunks

        mock_vector = MagicMock(spec=VectorSearchService)
        mock_vector.similarity_search = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id=c_dense.id,
                    document_id=c_dense.document_id,
                    document_name="dense.txt",
                    content=c_dense.content,
                    similarity_score=0.91,
                    chunk_index=1,
                ),
                SearchResult(
                    chunk_id=c_both.id,
                    document_id=c_both.document_id,
                    document_name="both.txt",
                    content=c_both.content,
                    similarity_score=0.84,
                    chunk_index=0,
                ),
            ]
        )

        mock_lexical = MagicMock(spec=LexicalSearchService)
        mock_lexical.rank_chunks = MagicMock(
            return_value=[
                (c_both, 5.2),
                (c_lexical, 3.8),
            ]
        )

        service = HybridSearchService(
            session=db_session,
            vector_search_service=mock_vector,
            lexical_search_service=mock_lexical,
            rerank_service=RerankService(),
            settings=Settings(_env_file=None, rrf_k=60, dense_weight=0.7, lexical_weight=0.3),  # type: ignore[call-arg]
        )

        results = await service.search(
            workspace_id=ws.id,
            query="hybrid pgvector PGVECTOR_RRF_42",
            top_k=2,
            search_mode="hybrid",
        )

        # Verify candidate pool multiplier top_k * 2 = 4 was used on both passes
        assert mock_vector.similarity_search.await_args.kwargs["top_k"] == 4
        assert mock_lexical.rank_chunks.call_args.kwargs["top_k"] == 4

        # c_both appears in both rankings -> highest combined RRF score -> ranked #1
        assert len(results) == 2
        assert results[0]["chunk_id"] == c_both.id
        assert results[0]["document_name"] == "both.txt"
        assert results[0]["match_type"] == "hybrid"
        assert results[0]["dense_rank"] == 2
        assert results[0]["lexical_rank"] == 1
        assert results[0]["dense_score"] == pytest.approx(0.84)
        assert results[0]["lexical_score"] == pytest.approx(5.2)
        expected_rrf = (0.7 / 62.0) + (0.3 / 61.0)
        assert results[0]["combined_score"] == pytest.approx(expected_rrf)

        # c_dense is dense rank 1 -> 0.7/61 > c_lexical (0.3/62)
        assert results[1]["chunk_id"] == c_dense.id
        assert results[1]["match_type"] == "semantic"

    async def test_hybrid_disabled_in_config_falls_back_to_semantic(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunks = await _seed_workspace_with_chunks(
            db_session,
            [("doc.txt", "Fallback verification text.")],
        )
        mock_vector = MagicMock(spec=VectorSearchService)
        mock_vector.similarity_search = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id=chunks[0].id,
                    document_id=chunks[0].document_id,
                    document_name="doc.txt",
                    content=chunks[0].content,
                    similarity_score=0.75,
                    chunk_index=0,
                )
            ]
        )
        mock_lexical = MagicMock(spec=LexicalSearchService)

        service = HybridSearchService(
            session=db_session,
            vector_search_service=mock_vector,
            lexical_search_service=mock_lexical,
            settings=Settings(_env_file=None, hybrid_search_enabled=False),  # type: ignore[call-arg]
        )

        results = await service.search(ws.id, "Fallback", top_k=5, search_mode="hybrid")
        mock_vector.similarity_search.assert_awaited_once()
        mock_lexical.rank_chunks.assert_not_called()
        assert results[0]["match_type"] == "semantic"

    async def test_invalid_search_mode_raises_value_error(
        self, db_session: AsyncSession
    ) -> None:
        service = HybridSearchService(session=db_session)
        with pytest.raises(ValueError, match="Invalid search_mode"):
            await service.search(uuid.uuid4(), "query", search_mode="invalid_mode")

    async def test_lexical_fetch_defers_embedding_column_projection(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunks = await _seed_workspace_with_chunks(
            db_session,
            [("deferred.txt", "Defer embedding projection during BM25 lexical scan.")],
        )
        ws_id = ws.id
        chunks[0].embedding = [0.1] * 1536
        await db_session.commit()
        db_session.expire_all()

        service = HybridSearchService(session=db_session)
        compiled_sql = str(service._build_workspace_chunks_stmt(ws_id).compile())
        assert "embedding" not in compiled_sql.lower()

        fetched_chunks, _, _ = await service._fetch_workspace_chunks(db_session, ws_id)
        assert len(fetched_chunks) == 1
        assert "embedding" in inspect(fetched_chunks[0]).unloaded

        results = await service.search(
            workspace_id=ws_id,
            query="BM25 lexical scan",
            top_k=5,
            search_mode="lexical",
        )
        assert len(results) == 1
        assert results[0]["match_type"] == "lexical"

    async def test_hybrid_score_threshold_compares_against_normalized_score(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunks = await _seed_workspace_with_chunks(
            db_session,
            [("norm.txt", "Hybrid normalized score threshold check.")],
        )
        c0 = chunks[0]
        mock_vector = MagicMock(spec=VectorSearchService)
        mock_vector.similarity_search = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id=c0.id,
                    document_id=c0.document_id,
                    document_name="norm.txt",
                    content=c0.content,
                    similarity_score=0.85,
                    chunk_index=0,
                )
            ]
        )

        service = HybridSearchService(
            session=db_session,
            vector_search_service=mock_vector,
            lexical_search_service=LexicalSearchService(),
            rerank_service=RerankService(),
        )
        # Rank 1 in both passes gives combined_score = 1/61 (~0.0164), normalized_score = 1.0.
        # A threshold of 0.8 (well above raw RRF 0.0164) must still retain the match.
        results = await service.search(
            workspace_id=ws.id,
            query="Hybrid normalized score",
            top_k=5,
            search_mode="hybrid",
            score_threshold=0.8,
        )
        assert len(results) == 1
        assert results[0]["normalized_score"] == pytest.approx(1.0)
        assert results[0]["combined_score"] == pytest.approx(1.0 / 61.0)


class TestHybridSearchAPIEndpoint:
    """Integration tests for POST /workspaces/{workspace_id}/search across search modes."""

    async def test_search_endpoint_supports_hybrid_semantic_and_lexical_modes(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Modes WS"})
        assert ws_res.status_code == 201
        ws_id = ws_res.json()["id"]

        await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={
                "file": (
                    "apollo.txt",
                    b"Apollo 11 landed on the Moon in 1969 with Neil Armstrong.",
                    "text/plain",
                )
            },
        )
        await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={
                "file": (
                    "culinary.txt",
                    b"Classic sourdough bread fermentation needs flour and water.",
                    "text/plain",
                )
            },
        )

        # Default (hybrid) mode
        res_hybrid = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "Apollo 11 Moon Armstrong", "top_k": 5},
        )
        assert res_hybrid.status_code == 200
        hybrid_data = res_hybrid.json()
        assert hybrid_data["search_mode"] == "hybrid"
        assert hybrid_data["results"][0]["document_name"] == "apollo.txt"
        assert hybrid_data["results"][0]["match_type"] == "hybrid"
        assert hybrid_data["results"][0]["combined_score"] is not None

        # Semantic mode
        res_semantic = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "Apollo 11 Moon", "search_mode": "semantic"},
        )
        assert res_semantic.status_code == 200
        sem_data = res_semantic.json()
        assert sem_data["search_mode"] == "semantic"
        assert sem_data["results"][0]["match_type"] == "semantic"

        # Lexical mode
        res_lexical = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "Armstrong", "search_mode": "lexical"},
        )
        assert res_lexical.status_code == 200
        lex_data = res_lexical.json()
        assert lex_data["search_mode"] == "lexical"
        assert len(lex_data["results"]) >= 1
        assert all(r["document_name"] == "apollo.txt" for r in lex_data["results"])
        assert lex_data["results"][0]["match_type"] == "lexical"
        assert lex_data["results"][0]["lexical_score"] > 0.0

    async def test_search_endpoint_invalid_mode_returns_422_and_missing_ws_404(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Invalid Mode WS"})
        ws_id = ws_res.json()["id"]

        bad_mode = await async_client.post(
            f"/workspaces/{ws_id}/search",
            json={"query": "test", "search_mode": "bm25_fuzzy"},
        )
        assert bad_mode.status_code == 422

        missing_ws = await async_client.post(
            f"/workspaces/{uuid.uuid4()}/search",
            json={"query": "test", "search_mode": "lexical"},
        )
        assert missing_ws.status_code == 404

    async def test_empty_workspace_search_returns_empty_across_all_modes(
        self, async_client: AsyncClient
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Cold Start WS"})
        assert ws_res.status_code == 201
        ws_id = ws_res.json()["id"]

        for mode in ("hybrid", "semantic", "lexical"):
            res = await async_client.post(
                f"/workspaces/{ws_id}/search",
                json={"query": "Olympus Mons", "search_mode": mode},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["search_mode"] == mode
            assert data["results"] == []
            assert data["total_results"] == 0

    async def test_stopwords_only_query_and_chunks_return_empty_without_errors(
        self, async_client: AsyncClient, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws, _ = await _seed_workspace_with_chunks(
            db_session,
            [("stopwords_only.txt", "the and or is in on of to !@# ???")],
            owner_id=test_user.id,
        )

        for query in ("the and or", "!!! ??? ---", "is it on the"):
            for mode in ("hybrid", "semantic", "lexical"):
                res = await async_client.post(
                    f"/workspaces/{ws.id}/search",
                    json={"query": query, "search_mode": mode},
                )
                assert res.status_code == 200
                data = res.json()
                assert data["results"] == []
                assert data["total_results"] == 0

    async def test_null_embeddings_handled_gracefully_across_modes(
        self, async_client: AsyncClient, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = Workspace(name="Null Embedding WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = Document(
            workspace_id=ws.id,
            filename="partial_vectors.txt",
            file_type="txt",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        chunk_null = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            content="ALPHAONLYTOKEN exists without embedding.",
            char_count=40,
            token_count=4,
            embedding=None,
        )
        chunk_vec = DocumentChunk(
            document_id=doc.id,
            chunk_index=1,
            content="BETAONLYTOKEN exists with valid embedding.",
            char_count=42,
            token_count=5,
            embedding=[0.1] * 1536,
        )
        db_session.add_all([chunk_null, chunk_vec])
        await db_session.commit()

        sem_res = await async_client.post(
            f"/workspaces/{ws.id}/search",
            json={"query": "ALPHAONLYTOKEN", "search_mode": "semantic"},
        )
        assert sem_res.status_code == 200
        sem_ids = {item["chunk_id"] for item in sem_res.json()["results"]}
        assert str(chunk_null.id) not in sem_ids

        lex_res = await async_client.post(
            f"/workspaces/{ws.id}/search",
            json={"query": "ALPHAONLYTOKEN", "search_mode": "lexical"},
        )
        assert lex_res.status_code == 200
        assert [item["chunk_id"] for item in lex_res.json()["results"]] == [str(chunk_null.id)]

        hyb_res = await async_client.post(
            f"/workspaces/{ws.id}/search",
            json={"query": "ALPHAONLYTOKEN", "search_mode": "hybrid"},
        )
        assert hyb_res.status_code == 200
        hyb_ids = {item["chunk_id"] for item in hyb_res.json()["results"]}
        assert str(chunk_null.id) in hyb_ids


from unittest.mock import AsyncMock as _HSAsyncMock

from app.config import Settings as _HSSettings
from app.services.hybrid_search_service import HybridSearchService as _HybridSearchService
from app.services.vector_search_service import VectorSearchService as _VectorSearchService


class TestMultiQueryHybridAndRelevanceFloor:
    """Tests for OP RAG batched multi-query retrieval and calibrated relevance floors."""

    async def test_search_multi_with_metrics_batches_sub_query_embeddings(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = Workspace(name="Batched MultiQuery WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc_a = Document(
            workspace_id=ws.id,
            filename="finance.txt",
            file_type="txt",
            status="indexed",
        )
        doc_b = Document(
            workspace_id=ws.id,
            filename="operations.txt",
            file_type="txt",
            status="indexed",
        )
        db_session.add_all([doc_a, doc_b])
        await db_session.flush()

        vec_finance = [1.0, 0.0] + [0.0] * 1534
        vec_ops = [0.0, 1.0] + [0.0] * 1534
        c1 = DocumentChunk(
            document_id=doc_a.id,
            chunk_index=1,
            content="Quarterly finance revenue grew 18%.",
            char_count=35,
            token_count=6,
            embedding=vec_finance,
        )
        c2 = DocumentChunk(
            document_id=doc_b.id,
            chunk_index=1,
            content="Factory operations uptime reached 99.4%.",
            char_count=40,
            token_count=6,
            embedding=vec_ops,
        )
        db_session.add_all([c1, c2])
        await db_session.commit()

        mock_embed = _HSAsyncMock()
        mock_embed.generate_embeddings.return_value = [vec_finance, vec_ops]

        settings = _HSSettings(
            openai_api_key="mock-key",
            embedding_provider="mock",
            rag_min_dense_similarity=0.22,
            rag_min_lexical_score=0.40,
        )
        vss = _VectorSearchService(embedding_service=mock_embed)
        hs = _HybridSearchService(vector_search_service=vss, settings=settings)

        results, metrics = await hs.search_multi_with_metrics(
            workspace_id=ws.id,
            queries=["Quarterly finance revenue", "Factory operations uptime"],
            primary_query="Quarterly finance revenue and Factory operations uptime",
            top_k=5,
            search_mode="hybrid",
            session=db_session,
        )

        # Single batched generate_embeddings call for both sub-queries
        mock_embed.generate_embeddings.assert_awaited_once_with(
            ["Quarterly finance revenue", "Factory operations uptime"]
        )
        returned_ids = {r["chunk_id"] for r in results}
        assert returned_ids == {c1.id, c2.id}
        assert metrics["candidates_retrieved"] == 2
        assert metrics["reranked_count"] == 2

    async def test_calibrated_relevance_floor_rejects_noise_and_bypasses_in_mock_mode(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = Workspace(name="Relevance Floor WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = Document(
            workspace_id=ws.id,
            filename="geology.txt",
            file_type="txt",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        doc_vec = [1.0, 0.0] + [0.0] * 1534
        low_chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=1,
            content="Basalt volcanic formations in northern ridges.",
            char_count=46,
            token_count=7,
            embedding=doc_vec,
        )
        db_session.add(low_chunk)
        await db_session.commit()

        # Vector with cos similarity ~0.10 (< 0.22 floor) and unrelated lexical tokens (< 0.40)
        off_topic_vec = [0.10, 0.99] + [0.0] * 1534
        mock_embed = _HSAsyncMock()
        mock_embed.generate_embeddings.return_value = [off_topic_vec]
        mock_embed.generate_embedding.return_value = off_topic_vec

        vss = _VectorSearchService(embedding_service=mock_embed)

        # Active production floor rejects low dense & low lexical noise
        strict_settings = _HSSettings(
            openai_api_key="sk-real-prod-key",
            embedding_provider="openai",
            rag_min_dense_similarity=0.22,
            rag_min_lexical_score=0.40,
        )
        strict_hs = _HybridSearchService(vector_search_service=vss, settings=strict_settings)
        strict_results, strict_metrics = await strict_hs.search_multi_with_metrics(
            workspace_id=ws.id,
            queries=["quantum computing cryptography", "post-quantum lattice"],
            top_k=5,
            search_mode="hybrid",
            session=db_session,
        )
        assert strict_results == []
        assert strict_metrics["chunks_retrieved"] == 0

        # Passing EITHER dense >= 0.22 OR lexical >= 0.40 admits the candidate
        mid_vec = [0.35, 0.93] + [0.0] * 1534
        mock_embed.generate_embeddings.return_value = [mid_vec]
        mock_embed.generate_embedding.return_value = mid_vec
        admitted_results, _ = await strict_hs.search_multi_with_metrics(
            workspace_id=ws.id,
            queries=["northern ridges", "geology overview"],
            top_k=5,
            search_mode="hybrid",
            session=db_session,
        )
        assert len(admitted_results) == 1

        # Mock mode bypasses the calibrated relevance floor so deterministic mock tests never get starved
        mock_embed.generate_embeddings.return_value = [off_topic_vec]
        mock_embed.generate_embedding.return_value = off_topic_vec
        mock_settings = _HSSettings(
            openai_api_key="mock-key",
            embedding_provider="mock",
            rag_min_dense_similarity=0.22,
            rag_min_lexical_score=0.40,
        )
        mock_hs = _HybridSearchService(vector_search_service=vss, settings=mock_settings)
        mock_results, _ = await mock_hs.search_multi_with_metrics(
            workspace_id=ws.id,
            queries=["unrelated token query", "another orthogonal clause"],
            top_k=5,
            search_mode="hybrid",
            session=db_session,
        )
        assert len(mock_results) == 1
