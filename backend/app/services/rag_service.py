"""OP RAG (Retrieval-Augmented Generation) service layer.

Orchestrates selective hybrid query planning, batched multi-query hybrid retrieval
with calibrated relevance floors, guaranteed Chunk #0 injection, second-stage
multi-signal reranking, neighbor window expansion, token-budgeted context packing,
streaming/non-streaming citation validation, and conversation persistence.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Optional

import anyio
from fastapi import HTTPException, status
from sqlalchemy import and_, or_, select, tuple_
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import defer

from app.chat_service import ChatService
from app.config import Settings, get_settings
from app.db.session import get_session_factory
from app.exceptions import LLMError
from app.llm_client import OpenAIClient
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.schemas.rag import (
    RAGMetrics,
    RAGQueryRequest,
    RAGResponse,
    RAGSourceCitation,
)
from app.services import conversation_service
from app.services.hybrid_search_service import ALLOWED_SEARCH_MODES, HybridSearchService
from app.services.lexical_search_service import fold_accents
from app.services.query_planner_service import QueryPlan, QueryPlannerService
from app.services.text_chunker import estimate_tokens
from app.services.vector_search_service import SearchResult, VectorSearchService

logger = logging.getLogger(__name__)

_CITATION_BRACKET_RE = re.compile(
    r"\[(?:Source|Fuente)\s+([0-9,\s]+)\]",
    re.IGNORECASE,
)


def _format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize a named Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _resolve_session_factory(
    session: AsyncSession | None = None,
) -> async_sessionmaker[AsyncSession]:
    """Return a session factory bound to the same async engine as ``session`` when available."""
    if session is not None and isinstance(session.bind, AsyncEngine):
        return async_sessionmaker(
            bind=session.bind,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
    return get_session_factory()


def _stitch_chunk_texts(first: str, second: str) -> str:
    """Join adjacent chunk texts while removing overlapping suffix/prefix seams."""
    left = first.rstrip()
    right = second.lstrip()
    if not left:
        return right
    if not right:
        return left
    max_overlap = min(len(left), len(right), 400)
    for overlap_len in range(max_overlap, 15, -1):
        if left[-overlap_len:] == right[:overlap_len]:
            return left + right[overlap_len:]
    return f"{left}\n{right}"


def validate_and_sanitize_citations(
    text: str,
    max_source_index: int,
) -> tuple[str, int]:
    """Verify every [Source N] / [Fuente N] marker against 1..max_source_index.

    Out-of-range indices (< 1 or > max_source_index) are stripped and counted.
    Multi-reference markers like [Source 1, 99] preserve valid entries ([Source 1])
    while stripping invalid ones.
    """
    if not text:
        return "", 0

    stripped_count = 0

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal stripped_count
        raw_nums = re.findall(r"\d+", match.group(1))
        valid_nums: list[int] = []
        for token in raw_nums:
            idx = int(token)
            if 1 <= idx <= max_source_index:
                if idx not in valid_nums:
                    valid_nums.append(idx)
            else:
                stripped_count += 1

        if not valid_nums:
            return ""
        return "".join(f"[Source {idx}]" for idx in valid_nums)

    sanitized = _CITATION_BRACKET_RE.sub(_replace_match, text)
    if stripped_count > 0:
        sanitized = re.sub(r"[ \t]{2,}", " ", sanitized)
        sanitized = re.sub(r"[ \t]+([,.;:!?])", r"\1", sanitized)
        sanitized = sanitized.strip()
    return sanitized, stripped_count


class _StreamingCitationSanitizer:
    """Lookahead buffer for SSE token streaming that sanitizes [Source N] in flight."""

    def __init__(self, max_source_index: int) -> None:
        self._max_source_index = max_source_index
        self._buffer = ""
        self.invalid_citations_stripped = 0

    def feed(self, token: str) -> str:
        if not token:
            return ""
        self._buffer += token
        out_parts: list[str] = []

        while self._buffer:
            open_idx = self._buffer.find("[")
            if open_idx == -1:
                out_parts.append(self._buffer)
                self._buffer = ""
                break

            if open_idx > 0:
                out_parts.append(self._buffer[:open_idx])
                self._buffer = self._buffer[open_idx:]

            close_idx = self._buffer.find("]")
            if close_idx != -1:
                candidate = self._buffer[: close_idx + 1]
                self._buffer = self._buffer[close_idx + 1 :]
                cleaned, stripped = validate_and_sanitize_citations(
                    candidate, self._max_source_index
                )
                self.invalid_citations_stripped += stripped
                out_parts.append(cleaned)
                continue

            # No closing ']' yet: release buffer if clearly not a citation marker or too long
            if "\n" in self._buffer or len(self._buffer) > 36:
                out_parts.append(self._buffer[0])
                self._buffer = self._buffer[1:]
                continue
            break

        raw_out = "".join(out_parts)
        return raw_out

    def flush(self) -> str:
        if not self._buffer:
            return ""
        cleaned, stripped = validate_and_sanitize_citations(
            self._buffer, self._max_source_index
        )
        self.invalid_citations_stripped += stripped
        self._buffer = ""
        return cleaned


class RAGService:
    """Service layer for workspace-scoped Retrieval-Augmented Generation."""

    def __init__(
        self,
        vector_search_service: Optional[VectorSearchService] = None,
        chat_service: Optional[ChatService] = None,
        settings: Optional[Settings] = None,
        hybrid_search_service: Optional[HybridSearchService] = None,
        query_planner_service: Optional[QueryPlannerService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_search_service = vector_search_service or VectorSearchService()
        self.hybrid_search_service = hybrid_search_service or HybridSearchService(
            vector_search_service=self.vector_search_service,
            settings=self.settings,
        )
        self._chat_service = chat_service
        if query_planner_service is not None:
            self.query_planner_service = query_planner_service
        else:
            llm_client = getattr(chat_service, "client", None) if chat_service else None
            self.query_planner_service = QueryPlannerService(
                settings=self.settings,
                llm_client=llm_client,
            )

    @property
    def chat_service(self) -> ChatService:
        """Provide or lazily initialize the ChatService."""
        if self._chat_service is not None:
            return self._chat_service
        client = OpenAIClient(self.settings)
        self._chat_service = ChatService(client)
        return self._chat_service

    @staticmethod
    def _to_search_result(item: SearchResult | dict[str, Any]) -> SearchResult:
        """Normalize a HybridSearchService dict or SearchResult into SearchResult."""
        if isinstance(item, SearchResult):
            return item
        return SearchResult(
            chunk_id=item["chunk_id"],
            document_id=item["document_id"],
            document_name=item["document_name"],
            content=item["content"],
            similarity_score=float(item.get("similarity_score", 0.0)),
            chunk_index=item["chunk_index"],
            metadata_json=dict(item["metadata_json"]) if item.get("metadata_json") else None,
            match_type=item.get("match_type"),
            combined_score=item.get("combined_score"),
            dense_score=item.get("dense_score"),
            lexical_score=item.get("lexical_score"),
            dense_rank=item.get("dense_rank"),
            lexical_rank=item.get("lexical_rank"),
        )

    def _resolve_search_mode(
        self,
        request: RAGQueryRequest,
        search_mode: str | None = None,
    ) -> str:
        """Resolve query-level search_mode, falling back to configured default."""
        if search_mode is not None:
            resolved = search_mode
        elif "search_mode" in request.model_fields_set:
            resolved = request.search_mode
        else:
            resolved = self.settings.hybrid_search_default_mode

        if resolved not in ALLOWED_SEARCH_MODES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Invalid search_mode '{resolved}'. "
                    f"Allowed values: {sorted(ALLOWED_SEARCH_MODES)}."
                ),
            )
        return resolved

    def _prune_history_by_token_budget(
        self,
        history: list[dict[str, str]],
        max_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Prune oldest historical turns first so total estimated tokens fit budget."""
        budget = (
            self.settings.chat_memory_max_tokens
            if max_tokens is None
            else max_tokens
        )
        if budget <= 0 or not history:
            return []

        valid_entries: list[dict[str, str]] = []
        for item in history:
            role = item.get("role", "")
            content = item.get("content", "")
            if (
                role not in {"system", "user", "assistant"}
                or not isinstance(content, str)
                or not content.strip()
            ):
                continue
            valid_entries.append({"role": role, "content": content})

        kept_reversed: list[dict[str, str]] = []
        used_tokens = 0
        for item in reversed(valid_entries):
            item_tokens = estimate_tokens(item["content"])
            if used_tokens + item_tokens > budget:
                break
            kept_reversed.append(item)
            used_tokens += item_tokens

        kept_reversed.reverse()
        dropped_count = len(valid_entries) - len(kept_reversed)
        if dropped_count > 0:
            logger.debug(
                "Pruned %d oldest history message(s) to stay within chat_memory_max_tokens=%d (used=%d)",
                dropped_count,
                budget,
                used_tokens,
            )
        return kept_reversed

    @staticmethod
    def _format_source_header(idx: int, chunk: SearchResult) -> str:
        meta = chunk.metadata_json or {}
        title = str(meta.get("title") or "").strip()
        section = str(meta.get("section_heading") or "").strip()
        page = meta.get("page_number")

        parts = [f"Document: {chunk.document_name}"]
        if title:
            parts.append(f"Title: {title}")
        if section:
            parts.append(f"Section: {section}")
        if page is not None:
            parts.append(f"Page: {page}")
        parts.append(f"Chunk #{chunk.chunk_index}")
        return f"--- [Source {idx}] {' | '.join(parts)} ---"

    def _pack_context_blocks(
        self,
        retrieved_chunks: Sequence[SearchResult | dict[str, Any]],
        expanded_texts: dict[uuid.UUID, str] | None = None,
    ) -> str:
        """Format and pack context blocks within rag_max_context_tokens budget."""
        budget = max(256, int(getattr(self.settings, "rag_max_context_tokens", 6000)))
        normalized = [self._to_search_result(c) for c in retrieved_chunks]
        expanded_map = expanded_texts or {}

        # Track (original_idx, chunk) prioritizing Fichas first for budget allocation,
        # while rendering final prompt blocks in natural 1..N citation order.
        indexed_items = list(enumerate(normalized, start=1))
        priority_order = sorted(
            indexed_items,
            key=lambda pair: (
                0
                if (
                    pair[1].chunk_index == 0
                    or (pair[1].metadata_json or {}).get("injected_as_ficha")
                )
                else 1,
                pair[0],
            ),
        )

        selected_blocks: dict[int, str] = {}
        used_tokens = 0

        for idx, chunk in priority_order:
            header = self._format_source_header(idx, chunk)
            candidate_body = expanded_map.get(chunk.chunk_id) or chunk.content
            block = f"{header}\n{candidate_body}"
            block_tokens = estimate_tokens(block)

            if used_tokens + block_tokens <= budget:
                selected_blocks[idx] = block
                used_tokens += block_tokens
                continue

            # Fall back to unexpanded anchor content before dropping a source
            if candidate_body != chunk.content:
                anchor_block = f"{header}\n{chunk.content}"
                anchor_tokens = estimate_tokens(anchor_block)
                if used_tokens + anchor_tokens <= budget:
                    selected_blocks[idx] = anchor_block
                    used_tokens += anchor_tokens
                    continue

            # Ensure at least the first source is included (truncated cleanly) if budget was tight
            if not selected_blocks:
                header_tokens = estimate_tokens(header) + 4
                remaining_chars = max(200, (budget - header_tokens) * 4)
                selected_blocks[idx] = f"{header}\n{candidate_body[:remaining_chars]}..."
                used_tokens = budget
                break

        ordered_blocks = [
            selected_blocks[idx]
            for idx in sorted(selected_blocks.keys())
        ]
        return "\n\n".join(ordered_blocks)

    def build_grounded_prompt(
        self,
        question: str,
        retrieved_chunks: Sequence[SearchResult | dict[str, Any]],
        history: list[dict[str, str]] | None = None,
        *,
        expanded_texts: dict[uuid.UUID, str] | None = None,
    ) -> list[ChatMessage]:
        """Construct a grounded prompt with provenance headers, token budget, and memory."""
        if not retrieved_chunks:
            system_prompt = (
                "You are an AI knowledge assistant answering questions based strictly on the "
                "user's workspace documents.\n"
                "No relevant documents or information were found in the workspace for this query.\n"
                "State clearly and honestly that no relevant information was found in the workspace "
                "documents to answer the question, and politely decline to speculate."
            )
        else:
            context_str = self._pack_context_blocks(
                retrieved_chunks, expanded_texts=expanded_texts
            )
            system_prompt = (
                "You are an AI knowledge assistant answering questions based strictly on the provided workspace context.\n"
                "Follow these strict grounding rules:\n"
                "1. Answer the question relying ONLY on the clear facts directly stated in the context sources below.\n"
                "2. Attribute facts and claims using bracketed source identifiers matching the provided sources (e.g., [Source 1], [Source 2]).\n"
                "3. For multi-part or comparative questions, address each sub-question systematically and cite the matching source(s) per part.\n"
                "4. Clearly distinguish confirmed facts from any part of the question that is NOT covered in the sources.\n"
                "5. Do NOT speculate, extrapolate, or invent citation numbers outside the provided context sources.\n\n"
                f"Context Sources:\n{context_str}"
            )

        messages: list[ChatMessage] = [ChatMessage(role="system", content=system_prompt)]
        if history:
            pruned_history = self._prune_history_by_token_budget(history)
            for item in pruned_history:
                role = item["role"]
                content = item["content"]
                if role == "user" and messages[-1].role == "user":
                    if messages[-1].content.strip() == content.strip():
                        continue
                    messages[-1] = ChatMessage(
                        role="user",
                        content=f"{messages[-1].content}\n\n{content}",
                    )
                else:
                    messages.append(ChatMessage(role=role, content=content))

        if messages[-1].role == "user":
            if messages[-1].content.strip() != question.strip():
                messages[-1] = ChatMessage(
                    role="user",
                    content=f"{messages[-1].content}\n\n{question}",
                )
        else:
            messages.append(ChatMessage(role="user", content=question))
        return messages

    async def _inject_ficha_chunks(
        self,
        *,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        retrieved_chunks: list[SearchResult],
        plan: QueryPlan,
    ) -> tuple[list[SearchResult], bool]:
        """Ensure Chunk #0 (Document Sheet) is included when plan.include_ficha is True."""
        if not plan.include_ficha:
            return retrieved_chunks, False

        stmt = (
            select(DocumentChunk, Document.filename)
            .options(defer(DocumentChunk.embedding))
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.workspace_id == workspace_id,
                Document.status == "indexed",
                DocumentChunk.chunk_index == 0,
            )
            .order_by(Document.created_at.desc())
        )
        rows = (await session.execute(stmt)).all()
        if not rows:
            return retrieved_chunks, False

        matched_doc_ids = [chunk.document_id for chunk in retrieved_chunks]
        entity_tokens = {
            fold_accents(ent).lower()
            for ent in plan.detected_entities
            if ent.strip()
        }

        def _doc_priority(pair: tuple[DocumentChunk, str]) -> tuple[int, int]:
            ch, fname = pair
            if ch.document_id in matched_doc_ids:
                return (0, matched_doc_ids.index(ch.document_id))
            haystack = fold_accents(
                f"{fname} {(ch.metadata_json or {}).get('title', '')}"
            ).lower()
            if entity_tokens and any(tok in haystack for tok in entity_tokens):
                return (1, 0)
            return (2, 0)

        sorted_fichas = sorted(rows, key=_doc_priority)[:3]
        target_ficha_ids = {ch.id for ch, _ in sorted_fichas}

        updated_list: list[SearchResult] = []
        existing_ficha_results: list[SearchResult] = []
        body_results: list[SearchResult] = []

        for chunk in retrieved_chunks:
            if chunk.chunk_id in target_ficha_ids or chunk.chunk_index == 0:
                meta = dict(chunk.metadata_json or {})
                meta["injected_as_ficha"] = True
                chunk.metadata_json = meta
                existing_ficha_results.append(chunk)
            else:
                body_results.append(chunk)

        existing_ids = {c.chunk_id for c in existing_ficha_results}
        injected_missing: list[SearchResult] = []
        for ch, fname in sorted_fichas:
            if ch.id in existing_ids:
                continue
            meta = dict(ch.metadata_json or {})
            meta["injected_as_ficha"] = True
            injected_missing.append(
                SearchResult(
                    chunk_id=ch.id,
                    document_id=ch.document_id,
                    document_name=fname,
                    content=ch.content,
                    similarity_score=1.0,
                    chunk_index=0,
                    metadata_json=meta,
                    match_type="hybrid",
                    combined_score=1.0,
                )
            )

        all_fichas = existing_ficha_results + injected_missing
        if not all_fichas:
            return retrieved_chunks, False

        # Place Fichas cleanly at front for metadata/global queries or Top-3 without evicting body chunks
        if plan.query_type in {"metadata_or_structure", "global_summary_or_compare"}:
            updated_list = all_fichas + body_results
        else:
            # Composite or follow-up with ficha need: ensure Ficha appears within Top-3
            updated_list = body_results[:1] + all_fichas + body_results[1:]

        return updated_list, True

    async def _expand_neighbor_windows(
        self,
        *,
        session: AsyncSession,
        retrieved_chunks: list[SearchResult],
    ) -> tuple[list[SearchResult], dict[uuid.UUID, str], int]:
        """Expand top body chunks with ±1 same-document/same-section neighbors in 1 SQL query."""
        expand_n = max(0, int(getattr(self.settings, "rag_neighbor_expand_top_n", 4)))
        if expand_n == 0 or not retrieved_chunks:
            return retrieved_chunks, {}, 0

        body_indices = [
            idx
            for idx, chunk in enumerate(retrieved_chunks)
            if chunk.chunk_index >= 1
        ][:expand_n]
        if not body_indices:
            return retrieved_chunks, {}, 0

        # Request ±1 body neighbors (strictly chunk_index >= 1 so Chunk #0 is never merged into body)
        neighbor_pairs: set[tuple[uuid.UUID, int]] = set()
        for idx in body_indices:
            anchor = retrieved_chunks[idx]
            if anchor.chunk_index > 1:
                neighbor_pairs.add((anchor.document_id, anchor.chunk_index - 1))
            neighbor_pairs.add((anchor.document_id, anchor.chunk_index + 1))

        if not neighbor_pairs:
            return retrieved_chunks, {}, 0

        stmt = (
            select(DocumentChunk)
            .options(defer(DocumentChunk.embedding))
            .where(
                tuple_(DocumentChunk.document_id, DocumentChunk.chunk_index).in_(
                    list(neighbor_pairs)
                )
            )
        )
        neighbor_rows = list((await session.execute(stmt)).scalars().all())
        neighbor_by_key: dict[tuple[uuid.UUID, int], DocumentChunk] = {
            (row.document_id, row.chunk_index): row
            for row in neighbor_rows
            if row.chunk_index >= 1
        }

        expanded_texts: dict[uuid.UUID, str] = {}
        merged_neighbor_keys: set[tuple[uuid.UUID, int]] = set()

        for idx in body_indices:
            anchor = retrieved_chunks[idx]
            anchor_heading = str(
                (anchor.metadata_json or {}).get("section_heading") or ""
            ).strip()

            window_chunks: list[tuple[int, str]] = []
            left_key = (anchor.document_id, anchor.chunk_index - 1)
            if anchor.chunk_index > 1 and left_key in neighbor_by_key:
                left_row = neighbor_by_key[left_key]
                left_heading = str(
                    (left_row.metadata_json or {}).get("section_heading") or ""
                ).strip()
                if left_heading == anchor_heading:
                    window_chunks.append((left_row.chunk_index, left_row.content))
                    merged_neighbor_keys.add(left_key)

            window_chunks.append((anchor.chunk_index, anchor.content))

            right_key = (anchor.document_id, anchor.chunk_index + 1)
            if right_key in neighbor_by_key:
                right_row = neighbor_by_key[right_key]
                right_heading = str(
                    (right_row.metadata_json or {}).get("section_heading") or ""
                ).strip()
                if right_heading == anchor_heading:
                    window_chunks.append((right_row.chunk_index, right_row.content))
                    merged_neighbor_keys.add(right_key)

            if len(window_chunks) > 1:
                stitched = window_chunks[0][1]
                for _, next_text in window_chunks[1:]:
                    stitched = _stitch_chunk_texts(stitched, next_text)
                expanded_texts[anchor.chunk_id] = stitched
                meta = dict(anchor.metadata_json or {})
                meta["neighbor_expanded"] = True
                meta["expanded_chunk_range"] = [
                    window_chunks[0][0],
                    window_chunks[-1][0],
                ]
                anchor.metadata_json = meta

        return retrieved_chunks, expanded_texts, len(merged_neighbor_keys)

    def _to_citations(
        self,
        retrieved_chunks: Sequence[SearchResult | dict[str, Any]],
    ) -> list[RAGSourceCitation]:
        """Convert internal search results into RAGSourceCitation models."""
        citations: list[RAGSourceCitation] = []
        for raw_chunk in retrieved_chunks:
            chunk = self._to_search_result(raw_chunk)
            citations.append(
                RAGSourceCitation(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    similarity_score=chunk.similarity_score,
                    match_type=chunk.match_type,  # type: ignore[arg-type]
                    combined_score=chunk.combined_score,
                    dense_score=chunk.dense_score,
                    lexical_score=chunk.lexical_score,
                    dense_rank=chunk.dense_rank,
                    lexical_rank=chunk.lexical_rank,
                    metadata_json=chunk.metadata_json,
                )
            )
        return citations

    @staticmethod
    def _estimate_prompt_tokens(messages: Sequence[ChatMessage]) -> int:
        """Estimate total tokens across all prompt messages."""
        return sum(estimate_tokens(msg.content) for msg in messages)

    @staticmethod
    def _safe_non_negative_float(value: Any) -> float:
        """Convert numeric value to a finite non-negative float."""
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(numeric) or numeric < 0.0:
            return 0.0
        return numeric

    @classmethod
    def _build_rag_metrics(
        cls,
        *,
        retrieval_metrics: dict[str, Any] | None,
        chunks_retrieved: int,
        search_mode: str,
        ttft_ms: float,
        llm_generation_ms: float,
        total_duration_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        invalid_citations_stripped: int = 0,
    ) -> RAGMetrics:
        """Assemble validated RAGMetrics telemetry payload."""
        ret = retrieval_metrics or {}
        safe_prompt = max(0, int(prompt_tokens))
        safe_completion = max(0, int(completion_tokens))
        safe_gen_ms = cls._safe_non_negative_float(llm_generation_ms)
        raw_tps = (
            (safe_completion / (safe_gen_ms / 1000.0)) if safe_gen_ms > 0.0 else 0.0
        )
        return RAGMetrics(
            dense_retrieval_ms=cls._safe_non_negative_float(ret.get("dense_retrieval_ms", 0.0)),
            lexical_retrieval_ms=cls._safe_non_negative_float(ret.get("lexical_retrieval_ms", 0.0)),
            rerank_ms=cls._safe_non_negative_float(ret.get("rerank_ms", 0.0)),
            total_retrieval_ms=cls._safe_non_negative_float(ret.get("total_retrieval_ms", 0.0)),
            ttft_ms=cls._safe_non_negative_float(ttft_ms),
            llm_generation_ms=safe_gen_ms,
            total_duration_ms=cls._safe_non_negative_float(total_duration_ms),
            prompt_tokens=safe_prompt,
            completion_tokens=safe_completion,
            total_tokens=safe_prompt + safe_completion,
            tokens_per_second=cls._safe_non_negative_float(raw_tps),
            chunks_retrieved=max(0, int(chunks_retrieved)),
            search_mode=str(ret.get("search_mode", search_mode)),
            query_type=str(ret.get("query_type", "factual")),
            planner_mode=str(ret.get("planner_mode", "heuristic")),
            sub_queries=list(ret.get("sub_queries") or []),
            planning_ms=cls._safe_non_negative_float(ret.get("planning_ms", 0.0)),
            candidates_retrieved=max(0, int(ret.get("candidates_retrieved", chunks_retrieved))),
            reranked_count=max(0, int(ret.get("reranked_count", chunks_retrieved))),
            neighbor_expanded_count=max(0, int(ret.get("neighbor_expanded_count", 0))),
            chunk_zero_injected=bool(ret.get("chunk_zero_injected", False)),
            invalid_citations_stripped=max(0, int(invalid_citations_stripped)),
        )

    async def _retrieve_chunks_with_metrics(
        self,
        *,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        query: str,
        top_k: int,
        search_mode: str,
        score_threshold: float,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[list[SearchResult], dict[uuid.UUID, str], dict[str, Any]]:
        """Execute query planning, multi-query hybrid retrieval, Ficha injection, and neighbor expansion."""
        plan = await self.query_planner_service.plan(query, history=history)
        llm_client = (
            getattr(self._chat_service, "client", None)
            if self._chat_service is not None
            else None
        )

        if hasattr(self.hybrid_search_service, "search_multi_with_metrics"):
            retrieved_raw, retrieval_metrics = (
                await self.hybrid_search_service.search_multi_with_metrics(
                    workspace_id=workspace_id,
                    queries=plan.sub_queries,
                    primary_query=plan.rewritten_query,
                    top_k=top_k,
                    search_mode=search_mode,
                    score_threshold=score_threshold,
                    llm_client=llm_client,
                    session=session,
                )
            )
        elif hasattr(self.hybrid_search_service, "search_with_metrics"):
            retrieved_raw, retrieval_metrics = (
                await self.hybrid_search_service.search_with_metrics(
                    workspace_id=workspace_id,
                    query=plan.rewritten_query,
                    top_k=top_k,
                    search_mode=search_mode,
                    score_threshold=score_threshold,
                    session=session,
                )
            )
        else:
            t_start = time.perf_counter()
            retrieved_raw = await self.hybrid_search_service.search(
                workspace_id=workspace_id,
                query=plan.rewritten_query,
                top_k=top_k,
                search_mode=search_mode,
                score_threshold=score_threshold,
                session=session,
            )
            retrieval_metrics = {
                "dense_retrieval_ms": 0.0,
                "lexical_retrieval_ms": 0.0,
                "rerank_ms": 0.0,
                "total_retrieval_ms": max(0.0, (time.perf_counter() - t_start) * 1000.0),
                "chunks_retrieved": len(retrieved_raw),
                "search_mode": search_mode,
                "candidates_retrieved": len(retrieved_raw),
                "reranked_count": len(retrieved_raw),
            }

        retrieved_chunks = [self._to_search_result(item) for item in retrieved_raw]
        retrieved_chunks, chunk_zero_injected = await self._inject_ficha_chunks(
            session=session,
            workspace_id=workspace_id,
            retrieved_chunks=retrieved_chunks,
            plan=plan,
        )
        retrieved_chunks, expanded_texts, neighbor_expanded_count = (
            await self._expand_neighbor_windows(
                session=session,
                retrieved_chunks=retrieved_chunks,
            )
        )

        retrieval_metrics["query_type"] = plan.query_type
        retrieval_metrics["planner_mode"] = plan.planner_mode
        retrieval_metrics["sub_queries"] = list(plan.sub_queries)
        retrieval_metrics["planning_ms"] = plan.planning_ms
        retrieval_metrics["chunk_zero_injected"] = chunk_zero_injected
        retrieval_metrics["neighbor_expanded_count"] = neighbor_expanded_count
        retrieval_metrics["chunks_retrieved"] = len(retrieved_chunks)
        return retrieved_chunks, expanded_texts, retrieval_metrics

    async def prepare_rag_context_with_telemetry(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
        history: list[dict[str, str]] | None = None,
        search_mode: str | None = None,
    ) -> tuple[list[RAGSourceCitation], list[ChatMessage], dict[str, Any]]:
        """Validate workspace, retrieve matching chunks with timing, and build grounded messages."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        resolved_mode = self._resolve_search_mode(request, search_mode=search_mode)
        retrieved_chunks, expanded_texts, retrieval_metrics = (
            await self._retrieve_chunks_with_metrics(
                session=session,
                workspace_id=workspace_id,
                query=request.question,
                top_k=request.top_k,
                search_mode=resolved_mode,
                score_threshold=request.score_threshold,
                history=history,
            )
        )

        messages = self.build_grounded_prompt(
            request.question,
            retrieved_chunks,
            history=history,
            expanded_texts=expanded_texts,
        )
        sources = self._to_citations(retrieved_chunks)
        return sources, messages, retrieval_metrics

    async def prepare_rag_stream_with_telemetry(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
        search_mode: str | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> tuple[
        uuid.UUID,
        list[RAGSourceCitation],
        list[ChatMessage],
        async_sessionmaker[AsyncSession],
        dict[str, Any],
        float,
    ]:
        """Prepare conversation memory, persist user message idempotently, and retrieve RAG context."""
        t_pipeline_start = time.perf_counter()
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        history: list[dict[str, str]] = []
        conversation = None
        is_retry_duplicate = False
        if request.conversation_id is not None:
            conversation = await conversation_service.get_conversation_record(
                db=session,
                conversation_id=request.conversation_id,
            )
            if (
                conversation.workspace_id is not None
                and conversation.workspace_id != workspace_id
            ):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        f"Conversation '{request.conversation_id}' not found "
                        f"in workspace '{workspace_id}'."
                    ),
                )
            history = await conversation_service.get_recent_history(
                db=session,
                conversation_id=conversation.id,
                limit=self.settings.chat_memory_window_size,
            )
            if (
                history
                and history[-1]["role"] == "user"
                and history[-1]["content"].strip() == request.question.strip()
            ):
                # Retrying an interrupted/failed user turn: reuse the pending user row
                is_retry_duplicate = True
                history = history[:-1]

        resolved_mode = self._resolve_search_mode(request, search_mode=search_mode)
        retrieved_chunks, expanded_texts, retrieval_metrics = (
            await self._retrieve_chunks_with_metrics(
                session=session,
                workspace_id=workspace_id,
                query=request.question,
                top_k=request.top_k,
                search_mode=resolved_mode,
                score_threshold=request.score_threshold,
                history=history,
            )
        )

        if conversation is None:
            conversation = await conversation_service.create_conversation(
                db=session,
                workspace_id=workspace_id,
                owner_id=owner_id,
            )

        if not is_retry_duplicate:
            await conversation_service.save_message(
                db=session,
                conversation_id=conversation.id,
                role="user",
                content=request.question,
            )
        await session.commit()

        messages = self.build_grounded_prompt(
            request.question,
            retrieved_chunks,
            history=history,
            expanded_texts=expanded_texts,
        )
        sources = self._to_citations(retrieved_chunks)
        session_factory = _resolve_session_factory(session)
        return (
            conversation.id,
            sources,
            messages,
            session_factory,
            retrieval_metrics,
            t_pipeline_start,
        )

    def _build_chat_request(
        self,
        messages: list[ChatMessage],
        request: RAGQueryRequest,
    ) -> ChatCompletionRequest:
        """Build a ChatCompletionRequest forwarding LLM overrides from a RAG query."""
        return ChatCompletionRequest(
            messages=messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

    async def answer_question(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
        search_mode: str | None = None,
    ) -> RAGResponse:
        """Execute the end-to-end RAG pipeline for a workspace."""
        t_pipeline_start = time.perf_counter()
        history: list[dict[str, str]] | None = None
        if request.conversation_id is not None:
            conversation = await conversation_service.get_conversation_record(
                db=session,
                conversation_id=request.conversation_id,
            )
            if (
                conversation.workspace_id is not None
                and conversation.workspace_id != workspace_id
            ):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        f"Conversation '{request.conversation_id}' not found "
                        f"in workspace '{workspace_id}'."
                    ),
                )
            history = await conversation_service.get_recent_history(
                db=session,
                conversation_id=conversation.id,
                limit=self.settings.chat_memory_window_size,
            )

        sources, messages, retrieval_metrics = (
            await self.prepare_rag_context_with_telemetry(
                session=session,
                workspace_id=workspace_id,
                request=request,
                history=history,
                search_mode=search_mode,
            )
        )
        chat_request = self._build_chat_request(messages, request)
        t_llm_start = time.perf_counter()
        chat_response = await self.chat_service.complete(chat_request)
        t_llm_end = time.perf_counter()

        sanitized_answer, stripped_citations = validate_and_sanitize_citations(
            chat_response.message,
            max_source_index=len(sources),
        )

        llm_generation_ms = max(0.0, (t_llm_end - t_llm_start) * 1000.0)
        total_duration_ms = max(0.0, (t_llm_end - t_pipeline_start) * 1000.0)
        prompt_tokens = (
            getattr(chat_response.usage, "prompt_tokens", None)
            or self._estimate_prompt_tokens(messages)
            if chat_response.usage is not None
            else self._estimate_prompt_tokens(messages)
        )
        completion_tokens = (
            getattr(chat_response.usage, "completion_tokens", None)
            or estimate_tokens(sanitized_answer)
            if chat_response.usage is not None
            else estimate_tokens(sanitized_answer)
        )
        resolved_mode = str(
            retrieval_metrics.get("search_mode")
            or self._resolve_search_mode(request, search_mode=search_mode)
        )
        rag_metrics = self._build_rag_metrics(
            retrieval_metrics=retrieval_metrics,
            chunks_retrieved=len(sources),
            search_mode=resolved_mode,
            ttft_ms=total_duration_ms,
            llm_generation_ms=llm_generation_ms,
            total_duration_ms=total_duration_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            invalid_citations_stripped=stripped_citations,
        )

        if request.conversation_id is not None:
            citations_payload = [source.model_dump(mode="json") for source in sources]
            metrics_payload = rag_metrics.model_dump(mode="json")
            await conversation_service.save_message(
                db=session,
                conversation_id=request.conversation_id,
                role="user",
                content=request.question,
            )
            await conversation_service.save_message(
                db=session,
                conversation_id=request.conversation_id,
                role="assistant",
                content=sanitized_answer,
                citations=citations_payload or None,
                metrics=metrics_payload,
            )
            await conversation_service.auto_title_conversation(
                db=session,
                conversation_id=request.conversation_id,
                first_prompt=request.question,
            )

        return RAGResponse(
            answer=sanitized_answer,
            sources=sources,
            model=chat_response.model,
            usage=chat_response.usage,
            context_found=len(sources) > 0,
            metrics=rag_metrics,
        )

    async def _persist_stream_completion(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        conversation_id: uuid.UUID,
        assistant_content: str,
        citations_payload: list[dict[str, Any]],
        user_prompt: str | None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        """Persist assistant response, citations, metrics, and auto-title in an isolated session."""
        isolated_session = session_factory()
        try:
            await conversation_service.save_message(
                db=isolated_session,
                conversation_id=conversation_id,
                role="assistant",
                content=assistant_content,
                citations=citations_payload or None,
                metrics=metrics,
            )
            if user_prompt:
                await conversation_service.auto_title_conversation(
                    db=isolated_session,
                    conversation_id=conversation_id,
                    first_prompt=user_prompt,
                )
            await isolated_session.commit()
        except BaseException:
            rollback_fn = getattr(isolated_session, "rollback", None)
            if callable(rollback_fn):
                with anyio.CancelScope(shield=True):
                    try:
                        rollback_res = rollback_fn()
                        if inspect.isawaitable(rollback_res):
                            await rollback_res
                    except Exception:
                        logger.exception("Rollback failed in isolated stream persistence session")
            raise
        finally:
            close_fn = getattr(isolated_session, "close", None)
            if callable(close_fn):
                with anyio.CancelScope(shield=True):
                    try:
                        close_res = close_fn()
                        if inspect.isawaitable(close_res):
                            await close_res
                    except Exception:
                        logger.debug(
                            "Ignoring error closing isolated stream persistence session",
                            exc_info=True,
                        )

    async def stream_rag_events(
        self,
        sources: list[RAGSourceCitation],
        messages: list[ChatMessage],
        request: RAGQueryRequest,
        conversation_id: uuid.UUID | None = None,
        user_prompt: str | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        retrieval_metrics: dict[str, Any] | None = None,
        pipeline_start: float | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE frames for sources, citation-validated streamed tokens, and telemetry metrics."""
        token_stream: Any = None
        t_pipeline_start = (
            pipeline_start if pipeline_start is not None else time.perf_counter()
        )
        prompt_tokens = self._estimate_prompt_tokens(messages)
        resolved_mode = str(
            (retrieval_metrics or {}).get("search_mode")
            or self._resolve_search_mode(request)
        )
        sanitizer = _StreamingCitationSanitizer(max_source_index=len(sources))

        try:
            sources_payload = [source.model_dump(mode="json") for source in sources]
            yield _format_sse_event("sources", {"sources": sources_payload})

            chat_request = self._build_chat_request(messages, request)
            accumulated_tokens: list[str] = []
            token_count = 0
            t_first_token: float | None = None
            token_stream = self.chat_service.stream(chat_request)
            async for token in token_stream:
                if t_first_token is None:
                    t_first_token = time.perf_counter()
                token_count += 1
                cleaned_chunk = sanitizer.feed(token)
                if cleaned_chunk:
                    accumulated_tokens.append(cleaned_chunk)
                    yield _format_sse_event("token", {"token": cleaned_chunk})

            tail = sanitizer.flush()
            if tail:
                accumulated_tokens.append(tail)
                yield _format_sse_event("token", {"token": tail})

            t_stream_end = time.perf_counter()
            full_response = "".join(accumulated_tokens)
            # Final pass to keep spacing clean if an invalid marker sat at a chunk seam
            full_response, extra_stripped = validate_and_sanitize_citations(
                full_response, max_source_index=len(sources)
            )
            total_stripped = sanitizer.invalid_citations_stripped + extra_stripped

            ttft_ms = (
                (t_first_token - t_pipeline_start) * 1000.0
                if t_first_token is not None
                else 0.0
            )
            llm_generation_ms = (
                (t_stream_end - t_first_token) * 1000.0
                if t_first_token is not None
                else 0.0
            )
            total_duration_ms = (t_stream_end - t_pipeline_start) * 1000.0
            completion_tokens = max(token_count, estimate_tokens(full_response))
            rag_metrics = self._build_rag_metrics(
                retrieval_metrics=retrieval_metrics,
                chunks_retrieved=len(sources),
                search_mode=resolved_mode,
                ttft_ms=ttft_ms,
                llm_generation_ms=llm_generation_ms,
                total_duration_ms=total_duration_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                invalid_citations_stripped=total_stripped,
            )
            metrics_payload = rag_metrics.model_dump(mode="json")

            if conversation_id is not None:
                factory = session_factory or get_session_factory()
                try:
                    await self._persist_stream_completion(
                        session_factory=factory,
                        conversation_id=conversation_id,
                        assistant_content=full_response,
                        citations_payload=sources_payload,
                        user_prompt=user_prompt if user_prompt is not None else request.question,
                        metrics=metrics_payload,
                    )
                except (asyncio.CancelledError, GeneratorExit):
                    raise
                except Exception:
                    logger.exception(
                        "Failed to persist completed RAG stream for conversation %s; "
                        "continuing to emit metrics and done frames.",
                        conversation_id,
                    )

            yield _format_sse_event("metrics", metrics_payload)
            yield _format_sse_event("done", {"finish_reason": "stop"})
        except asyncio.CancelledError:
            logger.info(
                "Client disconnected during RAG SSE stream (conversation=%s)",
                conversation_id,
            )
            raise
        except GeneratorExit:
            logger.info(
                "RAG SSE stream closed by consumer (conversation=%s)",
                conversation_id,
            )
            raise
        except Exception as exc:
            if isinstance(exc, LLMError):
                logger.warning("LLM error during RAG SSE stream: %s", exc)
            else:
                logger.exception("Unexpected error during RAG SSE stream")
            error_message = str(exc) or exc.__class__.__name__
            yield _format_sse_event("error", {"error": error_message})
        finally:
            if token_stream is not None:
                aclose = getattr(token_stream, "aclose", None)
                if callable(aclose):
                    with anyio.CancelScope(shield=True):
                        try:
                            close_res = aclose()
                            if inspect.isawaitable(close_res):
                                await close_res
                        except Exception:
                            logger.debug(
                                "Ignoring error closing inner token stream", exc_info=True
                            )

    async def answer_question_stream(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
        search_mode: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Execute retrieval, persist conversation turn, and stream SSE frames."""
        (
            conversation_id,
            sources,
            messages,
            session_factory,
            retrieval_metrics,
            pipeline_start,
        ) = await self.prepare_rag_stream_with_telemetry(
            session=session,
            workspace_id=workspace_id,
            request=request,
            search_mode=search_mode,
        )
        events = self.stream_rag_events(
            sources=sources,
            messages=messages,
            request=request,
            conversation_id=conversation_id,
            user_prompt=request.question,
            session_factory=session_factory,
            retrieval_metrics=retrieval_metrics,
            pipeline_start=pipeline_start,
        )
        try:
            async for frame in events:
                yield frame
        finally:
            aclose = getattr(events, "aclose", None)
            if callable(aclose):
                with anyio.CancelScope(shield=True):
                    try:
                        close_res = aclose()
                        if inspect.isawaitable(close_res):
                            await close_res
                    except Exception:
                        logger.debug(
                            "Ignoring error closing RAG event stream", exc_info=True
                        )
