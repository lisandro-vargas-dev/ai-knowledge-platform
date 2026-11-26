"""RAG (Retrieval-Augmented Generation) service layer.

Orchestrates vector similarity retrieval over workspace documents, injects sliding-window
conversation history for multi-turn memory, builds grounded prompts with strict
anti-hallucination constraints, calls the LLM completion service, compiles verified
source citations, and persists conversation turns.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Optional

import anyio
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.chat_service import ChatService
from app.config import Settings, get_settings
from app.db.session import get_session_factory
from app.exceptions import LLMError
from app.llm_client import OpenAIClient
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
from app.services.vector_search_service import SearchResult, VectorSearchService

logger = logging.getLogger(__name__)


def _format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize a named Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively using ~4 characters per token."""
    if not text:
        return 0
    return (len(text) + 3) // 4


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


class RAGService:
    """Service layer for workspace-scoped Retrieval-Augmented Generation."""

    def __init__(
        self,
        vector_search_service: Optional[VectorSearchService] = None,
        chat_service: Optional[ChatService] = None,
        settings: Optional[Settings] = None,
        hybrid_search_service: Optional[HybridSearchService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_search_service = vector_search_service or VectorSearchService()
        self.hybrid_search_service = hybrid_search_service or HybridSearchService(
            vector_search_service=self.vector_search_service,
            settings=self.settings,
        )
        self._chat_service = chat_service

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
            metadata_json=item.get("metadata_json"),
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

    def build_grounded_prompt(
        self,
        question: str,
        retrieved_chunks: Sequence[SearchResult | dict[str, Any]],
        history: list[dict[str, str]] | None = None,
    ) -> list[ChatMessage]:
        """Construct a grounded prompt with strict anti-hallucination rules and memory.

        If retrieved_chunks is empty, instructs the LLM to state clearly that no
        relevant information was found in the workspace documents.
        If retrieved_chunks is present, provides formatted context sources and
        instructs the LLM to attribute facts referencing context passages (e.g., [Source 1]).
        When historical turns are supplied, prunes oldest turns first to stay within
        ``chat_memory_max_tokens`` and prepends them between the system prompt and
        the current user question in chronological order.
        """
        if not retrieved_chunks:
            system_prompt = (
                "You are an AI knowledge assistant answering questions based strictly on the "
                "user's workspace documents.\n"
                "No relevant documents or information were found in the workspace for this query.\n"
                "State clearly and honestly that no relevant information was found in the workspace "
                "documents to answer the question, and politely decline to speculate."
            )
        else:
            context_blocks: list[str] = []
            for idx, raw_chunk in enumerate(retrieved_chunks, start=1):
                chunk = self._to_search_result(raw_chunk)
                context_blocks.append(
                    f"--- [Source {idx}] Document: {chunk.document_name} (Chunk #{chunk.chunk_index}) ---\n"
                    f"{chunk.content}"
                )
            context_str = "\n\n".join(context_blocks)

            system_prompt = (
                "You are an AI knowledge assistant answering questions based strictly on the provided workspace context.\n"
                "Follow these strict grounding rules:\n"
                "1. Answer the question relying ONLY on the clear facts directly stated in the context sources below.\n"
                "2. Attribute facts and claims using bracketed source identifiers (e.g., [Source 1], [Source 2]).\n"
                "3. If the context does not contain enough information to fully answer the question, explain what is "
                "known from the sources and clearly state what cannot be answered based on the provided material.\n"
                "4. Do NOT speculate, extrapolate, or hallucinate facts that are not explicitly stated in the context sources.\n\n"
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
    ) -> tuple[list[SearchResult], dict[str, Any]]:
        """Execute hybrid retrieval and return normalized chunks plus timing metrics."""
        if hasattr(self.hybrid_search_service, "search_with_metrics"):
            retrieved_raw, retrieval_metrics = (
                await self.hybrid_search_service.search_with_metrics(
                    workspace_id=workspace_id,
                    query=query,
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
                query=query,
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
            }
        retrieved_chunks = [self._to_search_result(item) for item in retrieved_raw]
        return retrieved_chunks, retrieval_metrics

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
        retrieved_chunks, retrieval_metrics = await self._retrieve_chunks_with_metrics(
            session=session,
            workspace_id=workspace_id,
            query=request.question,
            top_k=request.top_k,
            search_mode=resolved_mode,
            score_threshold=request.score_threshold,
        )

        messages = self.build_grounded_prompt(
            request.question,
            retrieved_chunks,
            history=history,
        )
        sources = self._to_citations(retrieved_chunks)
        return sources, messages, retrieval_metrics

    async def prepare_rag_context(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
        history: list[dict[str, str]] | None = None,
        search_mode: str | None = None,
    ) -> tuple[list[RAGSourceCitation], list[ChatMessage]]:
        """Validate workspace, retrieve matching chunks, and build grounded messages."""
        sources, messages, _ = await self.prepare_rag_context_with_telemetry(
            session=session,
            workspace_id=workspace_id,
            request=request,
            history=history,
            search_mode=search_mode,
        )
        return sources, messages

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
        """Prepare conversation memory, persist user message, and retrieve RAG context with telemetry."""
        t_pipeline_start = time.perf_counter()
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        history: list[dict[str, str]] = []
        conversation = None
        if request.conversation_id is not None:
            conversation = await conversation_service.get_conversation(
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

        resolved_mode = self._resolve_search_mode(request, search_mode=search_mode)
        retrieved_chunks, retrieval_metrics = await self._retrieve_chunks_with_metrics(
            session=session,
            workspace_id=workspace_id,
            query=request.question,
            top_k=request.top_k,
            search_mode=resolved_mode,
            score_threshold=request.score_threshold,
        )

        if conversation is None:
            conversation = await conversation_service.create_conversation(
                db=session,
                workspace_id=workspace_id,
                owner_id=owner_id,
            )

        await conversation_service.save_message(
            db=session,
            conversation_id=conversation.id,
            role="user",
            content=request.question,
        )
        # Commit before starting SSE streaming so the conversation and user turn
        # are visible to the isolated persistence session and no transaction stays open.
        await session.commit()

        messages = self.build_grounded_prompt(
            request.question,
            retrieved_chunks,
            history=history,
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

    async def prepare_rag_stream(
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
    ]:
        """Prepare conversation memory, persist user message, and retrieve RAG context."""
        (
            conversation_id,
            sources,
            messages,
            session_factory,
            _,
            _,
        ) = await self.prepare_rag_stream_with_telemetry(
            session=session,
            workspace_id=workspace_id,
            request=request,
            search_mode=search_mode,
            owner_id=owner_id,
        )
        return conversation_id, sources, messages, session_factory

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
            conversation = await conversation_service.get_conversation(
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
            or estimate_tokens(chat_response.message)
            if chat_response.usage is not None
            else estimate_tokens(chat_response.message)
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
                content=chat_response.message,
                citations=citations_payload or None,
                metrics=metrics_payload,
            )
            await conversation_service.auto_title_conversation(
                db=session,
                conversation_id=request.conversation_id,
                first_prompt=request.question,
            )

        return RAGResponse(
            answer=chat_response.message,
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
        """Yield SSE frames for pre-retrieved RAG sources, streamed LLM tokens, and telemetry metrics."""
        token_stream: Any = None
        t_pipeline_start = (
            pipeline_start if pipeline_start is not None else time.perf_counter()
        )
        prompt_tokens = self._estimate_prompt_tokens(messages)
        resolved_mode = str(
            (retrieval_metrics or {}).get("search_mode")
            or self._resolve_search_mode(request)
        )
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
                accumulated_tokens.append(token)
                yield _format_sse_event("token", {"token": token})

            t_stream_end = time.perf_counter()
            full_response = "".join(accumulated_tokens)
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
            )
            metrics_payload = rag_metrics.model_dump(mode="json")

            if conversation_id is not None:
                factory = session_factory or get_session_factory()
                await self._persist_stream_completion(
                    session_factory=factory,
                    conversation_id=conversation_id,
                    assistant_content=full_response,
                    citations_payload=sources_payload,
                    user_prompt=user_prompt if user_prompt is not None else request.question,
                    metrics=metrics_payload,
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
