"""Reciprocal Rank Fusion (RRF) and multi-signal second-stage reranking service."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Literal, Optional, Sequence

from app.models.document_chunk import DocumentChunk
from app.services.lexical_search_service import DEFAULT_STOPWORDS, fold_accents

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]+")
_QUOTED_PHRASE_RE = re.compile(r'["“«]([^"”»]{2,80})["”»]')
_CHAPTER_REF_RE = re.compile(
    r"\b(?:cap[íi]tulo|chapter|parte|part)\s+(\d+|[ivxlcdm]+)\b",
    re.IGNORECASE,
)
_STRUCTURAL_CUE_RE = re.compile(
    r"\b(?:pr[óo]logo|prologue|ep[íi]logo|epilogue|introducci[óo]n|introduction|conclusi[óo]n|conclusion)\b",
    re.IGNORECASE,
)


def _extract_meaningful_terms(text: str) -> list[str]:
    folded = fold_accents(text).lower()
    return [
        tok
        for tok in _TOKEN_RE.findall(folded)
        if tok and tok not in DEFAULT_STOPWORDS and len(tok) >= 2
    ]


class RerankService:
    """Service that fuses dense/lexical rankings via RRF and performs second-stage reranking."""

    @staticmethod
    def _extract_chunk_id(chunk: Any) -> Any:
        if isinstance(chunk, dict):
            return chunk.get("chunk_id") or chunk.get("id") or id(chunk)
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
        """Merge dense and lexical ranked lists using weighted Reciprocal Rank Fusion."""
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

    def fuse_multi_rankings(
        self,
        sub_query_rankings: Sequence[
            tuple[int, float, list[tuple[DocumentChunk, float]], list[tuple[DocumentChunk, float]]]
        ],
        *,
        k: int = 60,
        dense_weight: float = 0.7,
        lexical_weight: float = 0.3,
        top_k: int = 24,
    ) -> list[dict[str, Any]]:
        """Fuse dense + lexical rankings across multiple sub-queries with strict chunk deduplication."""
        if k < 0:
            raise ValueError("RRF smoothing constant k must be non-negative.")
        if dense_weight < 0.0 or lexical_weight < 0.0:
            raise ValueError("RRF ranking weights must be non-negative.")
        if top_k <= 0 or not sub_query_rankings:
            return []

        fused: dict[Any, dict[str, Any]] = {}
        max_possible_rrf = 0.0

        for sub_idx, query_weight, dense_results, lexical_results in sub_query_rankings:
            if query_weight <= 0.0:
                continue
            has_dense = bool(dense_results)
            has_lex = bool(lexical_results)
            if not has_dense and not has_lex:
                continue

            sub_weight_sum = (dense_weight if has_dense else 0.0) + (
                lexical_weight if has_lex else 0.0
            )
            max_possible_rrf += query_weight * (sub_weight_sum / (k + 1.0))

            seen_dense: set[Any] = set()
            dense_rank = 0
            for chunk, score in dense_results:
                key = self._extract_chunk_id(chunk)
                if key in seen_dense:
                    continue
                seen_dense.add(key)
                dense_rank += 1
                rrf_part = query_weight * dense_weight * (1.0 / (k + dense_rank))
                score_val = float(score)

                entry = fused.get(key)
                if entry is None:
                    fused[key] = {
                        "chunk": chunk,
                        "chunk_id": key,
                        "combined_score": rrf_part,
                        "dense_score": score_val,
                        "lexical_score": None,
                        "dense_rank": dense_rank,
                        "lexical_rank": None,
                        "matched_sub_queries": {sub_idx},
                    }
                else:
                    entry["combined_score"] += rrf_part
                    entry["matched_sub_queries"].add(sub_idx)
                    if entry["dense_score"] is None or score_val > entry["dense_score"]:
                        entry["dense_score"] = score_val
                    if entry["dense_rank"] is None or dense_rank < entry["dense_rank"]:
                        entry["dense_rank"] = dense_rank

            seen_lexical: set[Any] = set()
            lexical_rank = 0
            for chunk, score in lexical_results:
                key = self._extract_chunk_id(chunk)
                if key in seen_lexical:
                    continue
                seen_lexical.add(key)
                lexical_rank += 1
                rrf_part = query_weight * lexical_weight * (1.0 / (k + lexical_rank))
                score_val = float(score)

                entry = fused.get(key)
                if entry is None:
                    fused[key] = {
                        "chunk": chunk,
                        "chunk_id": key,
                        "combined_score": rrf_part,
                        "dense_score": None,
                        "lexical_score": score_val,
                        "dense_rank": None,
                        "lexical_rank": lexical_rank,
                        "matched_sub_queries": {sub_idx},
                    }
                else:
                    entry["combined_score"] += rrf_part
                    entry["matched_sub_queries"].add(sub_idx)
                    if entry["lexical_score"] is None or score_val > entry["lexical_score"]:
                        entry["lexical_score"] = score_val
                    if entry["lexical_rank"] is None or lexical_rank < entry["lexical_rank"]:
                        entry["lexical_rank"] = lexical_rank

        if not fused:
            return []

        entries = list(fused.values())
        for entry in entries:
            entry["matched_sub_queries"] = sorted(entry["matched_sub_queries"])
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

    @staticmethod
    def _compute_candidate_signal_score(
        candidate: dict[str, Any],
        *,
        all_query_terms: set[str],
        per_sub_terms: list[set[str]],
        phrase_patterns: list[str],
        chapter_markers: list[str],
        structural_cues: list[str],
        max_rrf: float,
    ) -> float:
        meta = candidate.get("metadata_json") or {}
        content = str(candidate.get("content") or "")
        title = str(meta.get("title") or candidate.get("document_name") or "")
        section = str(meta.get("section_heading") or "")

        searchable_folded = fold_accents(f"{title} {section} {content}").lower()
        header_folded = fold_accents(f"{title} {section}").lower()
        doc_terms = set(_TOKEN_RE.findall(searchable_folded))
        header_terms = set(_TOKEN_RE.findall(header_folded))

        # 1. Normalized RRF score across queries/passes (weight 0.40)
        combined = float(candidate.get("combined_score") or candidate.get("normalized_score") or 0.0)
        rrf_norm = (combined / max_rrf) if max_rrf > 0.0 else float(candidate.get("normalized_score") or 0.0)
        rrf_norm = max(0.0, min(1.0, rrf_norm))

        # 2. Raw dense cosine similarity signal (weight 0.25)
        raw_dense = candidate.get("dense_score")
        dense_sig = max(0.0, min(1.0, float(raw_dense))) if raw_dense is not None else 0.0

        # 3. Query & best sub-query term coverage (weight 0.20)
        if all_query_terms:
            overall_cov = len(all_query_terms & doc_terms) / len(all_query_terms)
            sub_cov = max(
                (len(st & doc_terms) / len(st) for st in per_sub_terms if st),
                default=overall_cov,
            )
            term_coverage = max(overall_cov, 0.85 * sub_cov)
        else:
            term_coverage = 0.0

        # 4. Exact phrase / chapter / structural marker boost (weight 0.10)
        exact_hits = 0
        exact_total = 0
        for phrase in phrase_patterns:
            exact_total += 1
            if phrase in searchable_folded:
                exact_hits += 1
        for marker in chapter_markers:
            exact_total += 1
            if marker in searchable_folded:
                exact_hits += 1
        for cue in structural_cues:
            exact_total += 1
            if cue in searchable_folded:
                exact_hits += 1

        if exact_total > 0:
            exact_boost = exact_hits / exact_total
        else:
            # Reward dense+lexical corroboration when no explicit structural marker was requested
            exact_boost = 1.0 if candidate.get("match_type") == "hybrid" else 0.0

        # 5. Document title & section heading match boost (weight 0.05)
        if all_query_terms and header_terms:
            header_cov = min(1.0, len(all_query_terms & header_terms) / max(1, min(3, len(all_query_terms))))
        else:
            header_cov = 0.0

        score = (
            0.40 * rrf_norm
            + 0.25 * dense_sig
            + 0.20 * term_coverage
            + 0.10 * exact_boost
            + 0.05 * header_cov
        )
        return max(0.0, min(1.0, score))

    async def rerank(
        self,
        candidates: list[dict[str, Any]],
        *,
        query: str,
        sub_queries: Sequence[str] | None = None,
        top_k: int = 8,
        llm_client: Any = None,
        llm_rerank_enabled: bool = False,
        allow_llm_in_tests: bool = False,
    ) -> list[dict[str, Any]]:
        """Perform second-stage multi-signal reranking with sub-query & document diversity."""
        if top_k <= 0 or not candidates:
            return []

        queries_list = list(sub_queries) if sub_queries else [query]
        all_query_terms = set(_extract_meaningful_terms(" ".join([query, *queries_list])))
        per_sub_terms = [set(_extract_meaningful_terms(sq)) for sq in queries_list]

        full_folded = fold_accents(" ".join([query, *queries_list])).lower()
        phrase_patterns = [
            fold_accents(m).lower().strip()
            for m in _QUOTED_PHRASE_RE.findall(query)
            if m.strip()
        ]
        chapter_markers = [
            fold_accents(m.group(0)).lower()
            for m in _CHAPTER_REF_RE.finditer(full_folded)
        ]
        structural_cues = [
            fold_accents(m.group(0)).lower()
            for m in _STRUCTURAL_CUE_RE.finditer(full_folded)
        ]

        max_rrf = max(
            (float(c.get("combined_score") or c.get("normalized_score") or 0.0) for c in candidates),
            default=0.0,
        )

        scored_candidates: list[dict[str, Any]] = []
        for cand in candidates:
            copy_cand = dict(cand)
            rerank_score = self._compute_candidate_signal_score(
                copy_cand,
                all_query_terms=all_query_terms,
                per_sub_terms=per_sub_terms,
                phrase_patterns=phrase_patterns,
                chapter_markers=chapter_markers,
                structural_cues=structural_cues,
                max_rrf=max_rrf,
            )
            copy_cand["rerank_score"] = rerank_score
            scored_candidates.append(copy_cand)

        # Diversity-aware greedy selection ensuring sub-queries and distinct documents get coverage
        remaining = list(scored_candidates)
        selected: list[dict[str, Any]] = []
        covered_sub_queries: set[int] = set()
        doc_counts: dict[Any, int] = {}

        all_available_subs = {
            sq
            for cand in remaining
            for sq in (cand.get("matched_sub_queries") or [])
        }
        distinct_docs = {cand.get("document_id") for cand in remaining}

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_effective = -1.0
            for idx, cand in enumerate(remaining):
                base = float(cand["rerank_score"])
                doc_id = cand.get("document_id")
                doc_used = doc_counts.get(doc_id, 0)

                # Soft diversity dampening when one document dominates and other docs remain unselected
                unseen_doc_exists = len(distinct_docs) > 1 and any(
                    doc_counts.get(other.get("document_id"), 0) == 0
                    for other in remaining
                )
                doc_factor = 1.0
                if doc_used >= 2 and unseen_doc_exists:
                    doc_factor = 0.80
                elif doc_used == 1 and len(distinct_docs) > 1 and len(selected) < len(distinct_docs):
                    doc_factor = 0.88

                # Sub-query coverage bonus when uncovered sub-queries exist
                cand_subs = set(cand.get("matched_sub_queries") or [])
                uncovered_hit = bool(cand_subs - covered_sub_queries)
                sub_bonus = 0.12 if (all_available_subs and uncovered_hit) else 0.0

                effective = base * doc_factor + sub_bonus
                if effective > best_effective:
                    best_effective = effective
                    best_idx = idx

            chosen = remaining.pop(best_idx)
            chosen["similarity_score"] = max(
                float(chosen.get("similarity_score") or 0.0),
                float(chosen["rerank_score"]),
            )
            selected.append(chosen)
            doc_id = chosen.get("document_id")
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            for sq in chosen.get("matched_sub_queries") or []:
                covered_sub_queries.add(sq)

        # Optional LLM listwise reranking over top candidates
        if (
            llm_rerank_enabled
            and llm_client is not None
            and len(selected) > 1
            and ("PYTEST_CURRENT_TEST" not in os.environ or allow_llm_in_tests)
        ):
            selected = await self._llm_listwise_rerank(
                query=query,
                candidates=selected,
                llm_client=llm_client,
            )

        return selected[:top_k]

    @staticmethod
    async def _llm_listwise_rerank(
        *,
        query: str,
        candidates: list[dict[str, Any]],
        llm_client: Any,
        timeout_seconds: float = 3.0,
    ) -> list[dict[str, Any]]:
        """Optionally reorder top candidates via a fast bounded LLM call with clean fallback."""
        pool = candidates[:15]
        snippets = "\n".join(
            f"[{i}] {str(c.get('content', ''))[:260]}"
            for i, c in enumerate(pool)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Order candidate passage indices by relevance to the query. "
                    'Respond ONLY with JSON: {"order": [0, 1, ...]}.'
                ),
            },
            {
                "role": "user",
                "content": f"Query: {query}\n\nCandidates:\n{snippets}",
            },
        ]
        try:
            resp = await asyncio.wait_for(
                llm_client.create_chat_completion(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=120,
                ),
                timeout=timeout_seconds,
            )
            raw = resp.choices[0].message.content or ""
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return candidates
            parsed = json.loads(match.group())
            order = parsed.get("order")
            if not isinstance(order, list):
                return candidates
            reordered: list[dict[str, Any]] = []
            seen: set[int] = set()
            for idx in order:
                if isinstance(idx, int) and 0 <= idx < len(pool) and idx not in seen:
                    seen.add(idx)
                    reordered.append(pool[idx])
            for idx, item in enumerate(pool):
                if idx not in seen:
                    reordered.append(item)
            reordered.extend(candidates[15:])
            return reordered
        except Exception:
            logger.debug("LLM reranker failed or timed out; keeping local ranking.", exc_info=True)
            return candidates
