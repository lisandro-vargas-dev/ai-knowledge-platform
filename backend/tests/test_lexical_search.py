"""Unit tests for LexicalSearchService (BM25 ranking, tokenization, and edge cases)."""

from __future__ import annotations

import math
import uuid

import pytest

from app.models.document_chunk import DocumentChunk
from app.services.lexical_search_service import LexicalSearchService


def _make_chunk(content: str, chunk_index: int = 0) -> DocumentChunk:
    return DocumentChunk(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=chunk_index,
        content=content,
        char_count=len(content),
        token_count=len(content.split()),
    )


class TestLexicalTokenization:
    """Verify lowercasing, punctuation stripping, whitespace splitting, and stopword removal."""

    def test_tokenize_lowercases_strips_punctuation_and_filters_stopwords(self) -> None:
        service = LexicalSearchService()
        tokens = service.tokenize("The Self-Attention mechanism is in Transformer_Models, right?!")
        assert tokens == ["self", "attention", "mechanism", "transformer", "models", "right"]

    def test_tokenize_empty_or_stopword_only_returns_empty(self) -> None:
        service = LexicalSearchService()
        assert service.tokenize("") == []
        assert service.tokenize("   \n\t  ") == []
        assert service.tokenize("... --- !!! ???") == []
        assert service.tokenize("The and or is in on of to") == []
        assert service.tokenize("El la de que en los las por para con") == []

    def test_tokenize_folds_spanish_diacritics_and_sanitizes_fts_queries(self) -> None:
        service = LexicalSearchService()
        assert service.tokenize("Jorge López y la Fábrica Educativa") == [
            "jorge",
            "lopez",
            "fabrica",
            "educativa",
        ]
        assert service.sanitize_fts_query('¿Qué dijo "López" sobre (Fábrica)* - 2024?') == (
            "dijo lopez fabrica 2024"
        )


class TestBM25Ranking:
    """Verify Okapi BM25 IDF, term frequency saturation, length normalization, and edge cases."""

    def test_exact_bm25_score_formula(self) -> None:
        service = LexicalSearchService(k1=1.5, b=0.75)
        c1 = _make_chunk("Mars has Olympus Mons volcano", chunk_index=0)
        c2 = _make_chunk("Sourdough bread uses wild fermentation", chunk_index=1)
        c3 = _make_chunk("Volcanoes on Mars and Earth", chunk_index=2)

        results = service.rank_chunks("Olympus Mons", [c1, c2, c3], top_k=10)
        assert len(results) == 1
        chunk, score = results[0]
        assert chunk.id == c1.id

        # Expected: N=3, n(olympus)=1, n(mons)=1, avgdl=(4+5+3)/3=4.0, |c1|=4
        expected_idf = math.log(((3 - 1 + 0.5) / (1 + 0.5)) + 1.0)
        expected_score = 2.0 * expected_idf  # tf=1, length_norm=1.0 -> (2.5/2.5)=1.0
        assert score == pytest.approx(expected_score, rel=1e-6)

    def test_higher_term_frequency_ranks_higher_with_saturation(self) -> None:
        service = LexicalSearchService()
        c_once = _make_chunk("quantum computing basics alpha beta gamma", chunk_index=0)
        c_twice = _make_chunk("quantum quantum computing basics alpha beta", chunk_index=1)
        c_unrelated = _make_chunk("cooking pasta recipe olive oil garlic", chunk_index=2)

        results = service.rank_chunks("quantum", [c_once, c_twice, c_unrelated], top_k=10)
        assert [c.id for c, _ in results] == [c_twice.id, c_once.id]
        assert results[0][1] > results[1][1]
        # Saturation: doubling TF gives less than double score
        assert results[0][1] < 2.0 * results[1][1]

    def test_length_normalization_prefers_shorter_focused_chunk(self) -> None:
        service = LexicalSearchService()
        short_chunk = _make_chunk("pgvector index", chunk_index=0)
        long_chunk = _make_chunk(
            "pgvector index plus many unrelated extra filler words explaining "
            "database storage architecture memory management latency optimization",
            chunk_index=1,
        )

        results = service.rank_chunks("pgvector", [long_chunk, short_chunk], top_k=5)
        assert [c.id for c, _ in results] == [short_chunk.id, long_chunk.id]
        assert results[0][1] > results[1][1]

    def test_rare_term_has_higher_idf_than_common_term(self) -> None:
        service = LexicalSearchService()
        c1 = _make_chunk("python fastapi backend", chunk_index=0)
        c2 = _make_chunk("python django backend", chunk_index=1)
        c3 = _make_chunk("python flask backend", chunk_index=2)

        results = service.rank_chunks("python fastapi", [c1, c2, c3], top_k=3)
        assert results[0][0].id == c1.id
        assert results[0][1] > results[1][1]

    def test_top_k_limits_results_and_handles_non_positive(self) -> None:
        service = LexicalSearchService()
        chunks = [
            _make_chunk(f"vector search chunk {'vector ' * i}", chunk_index=i)
            for i in range(5)
        ]

        top_two = service.rank_chunks("vector", chunks, top_k=2)
        assert len(top_two) == 2
        assert top_two[0][1] >= top_two[1][1]
        assert service.rank_chunks("vector", chunks, top_k=0) == []
        assert service.rank_chunks("vector", chunks, top_k=-1) == []

    def test_empty_inputs_and_no_matches_return_empty(self) -> None:
        service = LexicalSearchService()
        chunks = [_make_chunk("Deep learning transformers", chunk_index=0)]

        assert service.rank_chunks("", chunks) == []
        assert service.rank_chunks("   !@#   ", chunks) == []
        assert service.rank_chunks("the is and in", chunks) == []
        assert service.rank_chunks("transformers", []) == []
        assert service.rank_chunks("nonexistentkeyword", chunks) == []
        assert service.rank_chunks("transformers", [_make_chunk("the is on at")]) == []

    def test_invalid_bm25_hyperparameters_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="k1"):
            LexicalSearchService(k1=-0.1)
        with pytest.raises(ValueError, match="b"):
            LexicalSearchService(b=1.5)
        with pytest.raises(ValueError, match="b"):
            LexicalSearchService(b=-0.1)

    def test_tie_breaking_is_deterministic_regardless_of_input_order(self) -> None:
        service = LexicalSearchService()
        c_first = _make_chunk("Identical pgvector hybrid search content", chunk_index=0)
        c_second = _make_chunk("Identical pgvector hybrid search content", chunk_index=1)
        c_same_idx_low = DocumentChunk(
            id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
            document_id=uuid.uuid4(),
            chunk_index=2,
            content="Identical pgvector hybrid search content",
            char_count=40,
            token_count=5,
        )
        c_same_idx_high = DocumentChunk(
            id=uuid.UUID("00000000-0000-0000-0000-000000000002"),
            document_id=uuid.uuid4(),
            chunk_index=2,
            content="Identical pgvector hybrid search content",
            char_count=40,
            token_count=5,
        )

        forward = service.rank_chunks(
            "pgvector",
            [c_first, c_second, c_same_idx_low, c_same_idx_high],
            top_k=4,
        )
        reversed_input = service.rank_chunks(
            "pgvector",
            [c_same_idx_high, c_same_idx_low, c_second, c_first],
            top_k=4,
        )

        expected_order = [c_first.id, c_second.id, c_same_idx_low.id, c_same_idx_high.id]
        assert [c.id for c, _ in forward] == expected_order
        assert [c.id for c, _ in reversed_input] == expected_order

    def test_accent_folded_spanish_query_matches_accented_chunk(self) -> None:
        service = LexicalSearchService()
        c_accent = _make_chunk(
            "Jorge López fundó la Fábrica Educativa en Cochabamba.", chunk_index=0
        )
        c_other = _make_chunk("Receta tradicional de cocina italiana.", chunk_index=1)

        results = service.rank_chunks("Que fundo Lopez en la fabrica?", [c_other, c_accent], top_k=5)
        assert len(results) == 1
        assert results[0][0].id == c_accent.id
