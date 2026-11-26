"""Unit tests for RerankService Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import uuid

import pytest

from app.models.document_chunk import DocumentChunk
from app.services.rerank_service import RerankService


def _make_chunk(label: str, chunk_index: int = 0) -> DocumentChunk:
    return DocumentChunk(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=chunk_index,
        content=label,
        char_count=len(label),
        token_count=1,
    )


class TestRerankServiceRRF:
    """Verify RRF score computation, tie handling, weighting, and metadata breakdown."""

    def test_fuse_rankings_exact_rrf_calculation_and_breakdown(self) -> None:
        reranker = RerankService()
        c1 = _make_chunk("chunk-both-top", 0)
        c2 = _make_chunk("chunk-dense-only", 1)
        c3 = _make_chunk("chunk-lexical-only", 2)

        dense_results = [(c1, 0.92), (c2, 0.81)]
        lexical_results = [(c3, 4.5), (c1, 3.2)]

        fused = reranker.fuse_rankings(
            dense_results=dense_results,
            lexical_results=lexical_results,
            k=60,
            dense_weight=0.7,
            lexical_weight=0.3,
            top_k=10,
        )

        assert len(fused) == 3

        # c1: dense_rank=1, lexical_rank=2 -> 0.7/61 + 0.3/62
        expected_c1 = (0.7 / 61.0) + (0.3 / 62.0)
        # c2: dense_rank=2 only -> 0.7/62
        expected_c2 = 0.7 / 62.0
        # c3: lexical_rank=1 only -> 0.3/61
        expected_c3 = 0.3 / 61.0

        assert [item["chunk_id"] for item in fused] == [c1.id, c2.id, c3.id]

        top = fused[0]
        assert top["combined_score"] == pytest.approx(expected_c1, rel=1e-9)
        assert top["dense_score"] == pytest.approx(0.92)
        assert top["lexical_score"] == pytest.approx(3.2)
        assert top["dense_rank"] == 1
        assert top["lexical_rank"] == 2
        assert top["match_type"] == "hybrid"
        assert 0.0 < top["normalized_score"] <= 1.0

        second = fused[1]
        assert second["combined_score"] == pytest.approx(expected_c2, rel=1e-9)
        assert second["dense_score"] == pytest.approx(0.81)
        assert second["lexical_score"] is None
        assert second["dense_rank"] == 2
        assert second["lexical_rank"] is None
        assert second["match_type"] == "semantic"

        third = fused[2]
        assert third["combined_score"] == pytest.approx(expected_c3, rel=1e-9)
        assert third["dense_score"] is None
        assert third["lexical_score"] == pytest.approx(4.5)
        assert third["dense_rank"] is None
        assert third["lexical_rank"] == 1
        assert third["match_type"] == "lexical"

    def test_weights_control_combined_output_order(self) -> None:
        reranker = RerankService()
        c_dense = _make_chunk("dense-winner", 0)
        c_lexical = _make_chunk("lexical-winner", 1)

        dense_only = [(c_dense, 0.90)]
        lexical_only = [(c_lexical, 5.0)]

        # Dense-heavy weighting puts dense winner first
        dense_heavy = reranker.fuse_rankings(
            dense_only,
            lexical_only,
            k=60,
            dense_weight=0.8,
            lexical_weight=0.2,
            top_k=5,
        )
        assert [item["chunk_id"] for item in dense_heavy] == [c_dense.id, c_lexical.id]

        # Lexical-heavy weighting flips order to lexical winner first
        lexical_heavy = reranker.fuse_rankings(
            dense_only,
            lexical_only,
            k=60,
            dense_weight=0.2,
            lexical_weight=0.8,
            top_k=5,
        )
        assert [item["chunk_id"] for item in lexical_heavy] == [c_lexical.id, c_dense.id]

    def test_tie_handling_is_deterministic(self) -> None:
        reranker = RerankService()
        c_a = _make_chunk("chunk-a", 0)
        c_b = _make_chunk("chunk-b", 1)

        # Equal weights and swapped ranks -> identical combined_score
        fused = reranker.fuse_rankings(
            dense_results=[(c_a, 0.8), (c_b, 0.7)],
            lexical_results=[(c_b, 3.0), (c_a, 2.0)],
            k=60,
            dense_weight=0.5,
            lexical_weight=0.5,
            top_k=5,
        )
        assert len(fused) == 2
        assert fused[0]["combined_score"] == pytest.approx(fused[1]["combined_score"])
        # Tie-breaker prefers better dense_rank (c_a has dense_rank=1 vs c_b dense_rank=2)
        assert fused[0]["chunk_id"] == c_a.id
        assert fused[1]["chunk_id"] == c_b.id

    def test_top_k_deduplication_and_edge_cases(self) -> None:
        reranker = RerankService()
        c1 = _make_chunk("c1", 0)
        c2 = _make_chunk("c2", 1)
        c3 = _make_chunk("c3", 2)

        # Duplicate c1 in dense_results should not double-count
        fused = reranker.fuse_rankings(
            dense_results=[(c1, 0.9), (c1, 0.85), (c2, 0.7)],
            lexical_results=[(c3, 4.0), (c2, 2.0)],
            k=60,
            top_k=2,
        )
        assert len(fused) == 2
        # c2 is in both lists -> ranks #1 (0.7/62 + 0.3/62); c1 is #2 (0.7/61, not double-counted)
        assert fused[0]["chunk_id"] == c2.id
        assert fused[0]["dense_rank"] == 2
        assert fused[0]["lexical_rank"] == 2
        assert fused[1]["chunk_id"] == c1.id
        assert fused[1]["dense_rank"] == 1
        assert fused[1]["combined_score"] == pytest.approx(0.7 / 61.0)

        assert reranker.fuse_rankings([], [], k=60, top_k=5) == []
        assert reranker.fuse_rankings([(c1, 0.9)], [], k=60, top_k=0) == []

    def test_invalid_parameters_raise_value_error(self) -> None:
        reranker = RerankService()
        with pytest.raises(ValueError, match="k"):
            reranker.fuse_rankings([], [], k=-1)
        with pytest.raises(ValueError, match="weights"):
            reranker.fuse_rankings([], [], dense_weight=-0.5)
        with pytest.raises(ValueError, match="weights"):
            reranker.fuse_rankings([], [], lexical_weight=-0.1)


import asyncio
import json as _json
import uuid as _uuid
from types import SimpleNamespace as _SimpleNamespace
from unittest.mock import AsyncMock as _AsyncMock


def _make_rerank_candidate(
    *,
    doc_id: _uuid.UUID,
    doc_name: str,
    chunk_index: int,
    content: str,
    combined_score: float = 0.02,
    normalized_score: float = 0.70,
    dense_score: float | None = 0.65,
    lexical_score: float | None = 0.60,
    match_type: str = "hybrid",
    matched_sub_queries: list[int] | None = None,
    title: str = "",
    section_heading: str = "",
) -> dict[str, object]:
    return {
        "chunk_id": _uuid.uuid4(),
        "document_id": doc_id,
        "document_name": doc_name,
        "chunk_index": chunk_index,
        "content": content,
        "metadata_json": {
            "title": title or doc_name,
            "section_heading": section_heading,
        },
        "similarity_score": normalized_score,
        "combined_score": combined_score,
        "normalized_score": normalized_score,
        "dense_score": dense_score,
        "lexical_score": lexical_score,
        "dense_rank": 1,
        "lexical_rank": 1 if match_type == "hybrid" else None,
        "match_type": match_type,
        "matched_sub_queries": matched_sub_queries or [0],
    }


class TestMultiQueryAndSecondStageRerank:
    """Tests for multi-query RRF fusion and multi-signal second-stage reranking."""

    def test_fuse_multi_rankings_deduplicates_and_tracks_matched_sub_queries(self) -> None:
        service = RerankService()
        doc_id = _uuid.uuid4()
        shared_chunk = _SimpleNamespace(id=_uuid.uuid4(), document_id=doc_id, chunk_index=1, content="Shared evidence")
        chunk_a = _SimpleNamespace(id=_uuid.uuid4(), document_id=doc_id, chunk_index=2, content="Subquery 0 only")
        chunk_b = _SimpleNamespace(id=_uuid.uuid4(), document_id=doc_id, chunk_index=3, content="Subquery 1 only")

        rankings = [
            (0, 1.0, [(chunk_a, 0.90), (shared_chunk, 0.72)], [(shared_chunk, 1.4)]),
            (1, 0.9, [(shared_chunk, 0.85), (chunk_b, 0.80)], [(chunk_b, 1.2)]),
        ]

        fused = service.fuse_multi_rankings(rankings, k=60, top_k=10)
        by_id = {entry["chunk_id"]: entry for entry in fused}

        assert len(fused) == 3
        assert by_id[shared_chunk.id]["matched_sub_queries"] == [0, 1]
        assert by_id[shared_chunk.id]["dense_score"] == 0.85
        assert by_id[shared_chunk.id]["dense_rank"] == 1
        assert by_id[shared_chunk.id]["match_type"] == "hybrid"
        # Shared evidence appearing across both sub-queries ranks #1
        assert fused[0]["chunk_id"] == shared_chunk.id

    def test_rerank_boosts_chapter_marker_and_exact_phrase_over_generic_rrf(self) -> None:
        service = RerankService()
        doc_id = _uuid.uuid4()

        generic = _make_rerank_candidate(
            doc_id=doc_id,
            doc_name="Manual.pdf",
            chunk_index=1,
            content="General overview mentioning architecture concepts briefly.",
            combined_score=0.025,
            normalized_score=0.80,
            dense_score=0.70,
            match_type="semantic",
            section_heading="Introduction",
        )
        exact_target = _make_rerank_candidate(
            doc_id=doc_id,
            doc_name="Manual.pdf",
            chunk_index=2,
            content='In Capítulo 2 we define the "zero trust perimeter" standard.',
            combined_score=0.024,
            normalized_score=0.78,
            dense_score=0.74,
            match_type="hybrid",
            section_heading="Capítulo 2 Zero Trust",
        )

        reranked = asyncio.run(
            service.rerank(
                [generic, exact_target],
                query='What does Capítulo 2 say about "zero trust perimeter"?',
                top_k=2,
            )
        )

        assert reranked[0]["chunk_id"] == exact_target["chunk_id"]
        assert reranked[0]["rerank_score"] > reranked[1]["rerank_score"]

    def test_rerank_applies_document_diversity_and_sub_query_coverage(self) -> None:
        service = RerankService()
        doc_a = _uuid.uuid4()
        doc_b = _uuid.uuid4()

        a1 = _make_rerank_candidate(
            doc_id=doc_a,
            doc_name="DocA.pdf",
            chunk_index=1,
            content="Alpha details for part one.",
            combined_score=0.030,
            normalized_score=0.95,
            dense_score=0.85,
            matched_sub_queries=[0],
        )
        a2 = _make_rerank_candidate(
            doc_id=doc_a,
            doc_name="DocA.pdf",
            chunk_index=2,
            content="More Alpha details for part one.",
            combined_score=0.029,
            normalized_score=0.92,
            dense_score=0.82,
            matched_sub_queries=[0],
        )
        b1 = _make_rerank_candidate(
            doc_id=doc_b,
            doc_name="DocB.pdf",
            chunk_index=1,
            content="Beta comparison details for part two.",
            combined_score=0.027,
            normalized_score=0.88,
            dense_score=0.80,
            matched_sub_queries=[1],
        )

        reranked = asyncio.run(
            service.rerank(
                [a1, a2, b1],
                query="Compare Alpha and Beta details",
                sub_queries=["Alpha part one", "Beta part two"],
                top_k=2,
            )
        )

        selected_docs = {item["document_id"] for item in reranked}
        assert selected_docs == {doc_a, doc_b}

    def test_llm_listwise_rerank_reorders_and_falls_back_on_error(self) -> None:
        service = RerankService()
        doc_id = _uuid.uuid4()
        c0 = _make_rerank_candidate(
            doc_id=doc_id, doc_name="A.pdf", chunk_index=1, content="Candidate zero", combined_score=0.030
        )
        c1 = _make_rerank_candidate(
            doc_id=doc_id, doc_name="A.pdf", chunk_index=2, content="Candidate one", combined_score=0.020
        )

        mock_llm = _AsyncMock()
        mock_llm.create_chat_completion.return_value = _SimpleNamespace(
            choices=[_SimpleNamespace(message=_SimpleNamespace(content=_json.dumps({"order": [1, 0]})))]
        )

        reordered = asyncio.run(
            service.rerank(
                [c0, c1],
                query="Candidate test",
                top_k=2,
                llm_client=mock_llm,
                llm_rerank_enabled=True,
                allow_llm_in_tests=True,
            )
        )
        assert [c["chunk_index"] for c in reordered] == [2, 1]

        # Error fallback preserves local deterministic ranking
        failing_llm = _AsyncMock()
        failing_llm.create_chat_completion.side_effect = RuntimeError("upstream 503")
        fallback = asyncio.run(
            service.rerank(
                [c0, c1],
                query="Candidate test",
                top_k=2,
                llm_client=failing_llm,
                llm_rerank_enabled=True,
                allow_llm_in_tests=True,
            )
        )
        assert [c["chunk_index"] for c in fallback] == [1, 2]
