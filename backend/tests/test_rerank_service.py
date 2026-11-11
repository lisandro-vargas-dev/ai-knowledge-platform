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
