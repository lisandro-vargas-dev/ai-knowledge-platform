"""Reciprocal Rank Fusion (RRF) re-ranking service."""

from __future__ import annotations

from typing import Any, Literal

from app.models.document_chunk import DocumentChunk


class RerankService:
    """Service that fuses dense vector and lexical BM25 rankings using RRF."""

    @staticmethod
    def _extract_chunk_id(chunk: Any) -> Any:
        chunk_id = getattr(chunk, "id", None)
        if chunk_id is None:
            chunk_id = getattr(chunk, "chunk_id", None)
        return chunk_id if chunk_id is not None else id(chunk)

    def fuse_rankings(
        self,
        dense_results: list[tuple[DocumentChunk, float]],
        lexical_results: list[tuple[DocumentChunk, float]],
        k: int = 60,
        dense_weight: float = 0.7,
        lexical_weight: float = 0.3,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Merge dense and lexical ranked lists using weighted Reciprocal Rank Fusion.

        Computes:
            RRF(d) = sum_{m in M} w_m * (1 / (k + rank_m(d)))
        where rank_m(d) is the 1-based rank of chunk d in ranking list m.
        """
        if k < 0:
            raise ValueError("RRF smoothing constant k must be non-negative.")
        if dense_weight < 0.0 or lexical_weight < 0.0:
            raise ValueError("RRF ranking weights must be non-negative.")
        if top_k <= 0 or (not dense_results and not lexical_results):
            return []

        fused: dict[Any, dict[str, Any]] = {}

        dense_rank = 0
        for chunk, score in dense_results:
            key = self._extract_chunk_id(chunk)
            if key in fused:
                continue
            dense_rank += 1
            rrf_part = dense_weight * (1.0 / (k + dense_rank))
            fused[key] = {
                "chunk": chunk,
                "chunk_id": key,
                "combined_score": rrf_part,
                "dense_score": float(score),
                "lexical_score": None,
                "dense_rank": dense_rank,
                "lexical_rank": None,
            }

        lexical_rank = 0
        seen_lexical: set[Any] = set()
        for chunk, score in lexical_results:
            key = self._extract_chunk_id(chunk)
            if key in seen_lexical:
                continue
            seen_lexical.add(key)
            lexical_rank += 1
            rrf_part = lexical_weight * (1.0 / (k + lexical_rank))

            if key in fused:
                entry = fused[key]
                entry["combined_score"] += rrf_part
                entry["lexical_score"] = float(score)
                entry["lexical_rank"] = lexical_rank
            else:
                fused[key] = {
                    "chunk": chunk,
                    "chunk_id": key,
                    "combined_score": rrf_part,
                    "dense_score": None,
                    "lexical_score": float(score),
                    "dense_rank": None,
                    "lexical_rank": lexical_rank,
                }

        weight_sum = dense_weight + lexical_weight
        max_possible_rrf = (weight_sum / (k + 1.0)) if weight_sum > 0.0 else 0.0

        entries = list(fused.values())
        for entry in entries:
            if max_possible_rrf > 0.0:
                entry["normalized_score"] = min(1.0, entry["combined_score"] / max_possible_rrf)
            else:
                entry["normalized_score"] = 0.0

            match_type: Literal["hybrid", "semantic", "lexical"]
            if entry["dense_rank"] is not None and entry["lexical_rank"] is not None:
                match_type = "hybrid"
            elif entry["dense_rank"] is not None:
                match_type = "semantic"
            else:
                match_type = "lexical"
            entry["match_type"] = match_type

        entries.sort(
            key=lambda item: (
                -item["combined_score"],
                item["dense_rank"] if item["dense_rank"] is not None else float("inf"),
                item["lexical_rank"] if item["lexical_rank"] is not None else float("inf"),
                -(item["dense_score"] if item["dense_score"] is not None else 0.0),
                -(item["lexical_score"] if item["lexical_score"] is not None else 0.0),
                str(item["chunk_id"]),
            )
        )

        return entries[:top_k]
