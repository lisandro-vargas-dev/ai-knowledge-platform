"""RAG (Retrieval-Augmented Generation) service layer.

Orchestrates vector similarity retrieval over workspace documents, injects sliding-window
conversation history for multi-turn memory, builds grounded prompts with strict
anti-hallucination constraints, calls the LLM completion service, compiles verified
source citations, and persists conversation turns.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.chat_service import ChatService
from app.config import Settings, get_settings
from app.db.session import get_session_factory
from app.exceptions import LLMError
from app.llm_client import OpenAIClient
from app.models.workspace import Workspace
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.schemas.rag import RAGQueryRequest, RAGResponse, RAGSourceCitation
from app.services import conversation_service
from app.services.vector_search_service import SearchResult, VectorSearchService

logger = logging.getLogger(__name__)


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


class RAGService:
    """Service layer for workspace-scoped Retrieval-Augmented Generation."""

    def __init__(
        self,
        vector_search_service: Optional[VectorSearchService] = None,
        chat_service: Optional[ChatService] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.vector_search_service = vector_search_service or VectorSearchService()
        self._chat_service = chat_service
        self.settings = settings or get_settings()

    @property
    def chat_service(self) -> ChatService:
        """Provide or lazily initialize the ChatService."""
        if self._chat_service is not None:
            return self._chat_service
        client = OpenAIClient(self.settings)
        self._chat_service = ChatService(client)
        return self._chat_service

    def build_grounded_prompt(
        self,
        question: str,
        retrieved_chunks: list[SearchResult],
        history: list[dict[str, str]] | None = None,
    ) -> list[ChatMessage]:
        """Construct a grounded prompt with strict anti-hallucination rules and memory.

        If retrieved_chunks is empty, instructs the LLM to state clearly that no
        relevant information was found in the workspace documents.
        If retrieved_chunks is present, provides formatted context sources and
        instructs the LLM to attribute facts referencing context passages (e.g., [Source 1]).
        When historical turns are supplied, prepends them between the system prompt
        and the current user question.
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
            for idx, chunk in enumerate(retrieved_chunks, start=1):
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
            for item in history:
                role = item.get("role", "")
                content = item.get("content", "")
                if role in {"system", "user", "assistant"} and content:
                    messages.append(ChatMessage(role=role, content=content))
        messages.append(ChatMessage(role="user", content=question))
        return messages

    def _to_citations(self, retrieved_chunks: list[SearchResult]) -> list[RAGSourceCitation]:
        """Convert internal search results into RAGSourceCitation models."""
        return [
            RAGSourceCitation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                similarity_score=chunk.similarity_score,
                metadata_json=chunk.metadata_json,
            )
            for chunk in retrieved_chunks
        ]

    async def prepare_rag_context(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[list[RAGSourceCitation], list[ChatMessage]]:
        """Validate workspace, retrieve matching chunks, and build grounded messages."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        retrieved_chunks = await self.vector_search_service.search_similar_chunks(
            session=session,
            workspace_id=workspace_id,
            query_text=request.question,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
        )

        messages = self.build_grounded_prompt(
            request.question,
            retrieved_chunks,
            history=history,
        )
        sources = self._to_citations(retrieved_chunks)
        return sources, messages

    async def prepare_rag_stream(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
    ) -> tuple[
        uuid.UUID,
        list[RAGSourceCitation],
        list[ChatMessage],
        async_sessionmaker[AsyncSession],
    ]:
        """Prepare conversation memory, persist user message, and retrieve RAG context."""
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

        retrieved_chunks = await self.vector_search_service.search_similar_chunks(
            session=session,
            workspace_id=workspace_id,
            query_text=request.question,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
        )

        if conversation is None:
            conversation = await conversation_service.create_conversation(
                db=session,
                workspace_id=workspace_id,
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
        return conversation.id, sources, messages, session_factory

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
    ) -> RAGResponse:
        """Execute the end-to-end RAG pipeline for a workspace."""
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

        sources, messages = await self.prepare_rag_context(
            session=session,
            workspace_id=workspace_id,
            request=request,
            history=history,
        )
        chat_request = self._build_chat_request(messages, request)
        chat_response = await self.chat_service.complete(chat_request)

        if request.conversation_id is not None:
            citations_payload = [source.model_dump(mode="json") for source in sources]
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
        )

    async def _persist_stream_completion(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        conversation_id: uuid.UUID,
        assistant_content: str,
        citations_payload: list[dict[str, Any]],
        user_prompt: str | None,
    ) -> None:
        """Persist assistant response, citations, and auto-title in an isolated session."""
        async with session_factory() as isolated_session:
            try:
                await conversation_service.save_message(
                    db=isolated_session,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=assistant_content,
                    citations=citations_payload or None,
                )
                if user_prompt:
                    await conversation_service.auto_title_conversation(
                        db=isolated_session,
                        conversation_id=conversation_id,
                        first_prompt=user_prompt,
                    )
                await isolated_session.commit()
            except Exception:
                await isolated_session.rollback()
                raise

    async def stream_rag_events(
        self,
        sources: list[RAGSourceCitation],
        messages: list[ChatMessage],
        request: RAGQueryRequest,
        conversation_id: uuid.UUID | None = None,
        user_prompt: str | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE frames for pre-retrieved RAG sources and streamed LLM tokens."""
        sources_payload = [source.model_dump(mode="json") for source in sources]
        yield _format_sse_event("sources", {"sources": sources_payload})

        chat_request = self._build_chat_request(messages, request)
        accumulated_tokens: list[str] = []
        try:
            async for token in self.chat_service.stream(chat_request):
                accumulated_tokens.append(token)
                yield _format_sse_event("token", {"token": token})

            if conversation_id is not None:
                factory = session_factory or get_session_factory()
                await self._persist_stream_completion(
                    session_factory=factory,
                    conversation_id=conversation_id,
                    assistant_content="".join(accumulated_tokens),
                    citations_payload=sources_payload,
                    user_prompt=user_prompt if user_prompt is not None else request.question,
                )

            yield _format_sse_event("done", {"finish_reason": "stop"})
        except asyncio.CancelledError:
            logger.info(
                "Client disconnected during RAG SSE stream (conversation=%s)",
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

    async def answer_question_stream(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
    ) -> AsyncGenerator[str, None]:
        """Execute retrieval, persist conversation turn, and stream SSE frames."""
        conversation_id, sources, messages, session_factory = await self.prepare_rag_stream(
            session=session,
            workspace_id=workspace_id,
            request=request,
        )
        async for frame in self.stream_rag_events(
            sources=sources,
            messages=messages,
            request=request,
            conversation_id=conversation_id,
            user_prompt=request.question,
            session_factory=session_factory,
        ):
            yield frame
