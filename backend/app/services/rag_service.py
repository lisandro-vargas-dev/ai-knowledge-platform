"""RAG (Retrieval-Augmented Generation) service layer.

Orchestrates vector similarity retrieval over workspace documents, builds grounded
prompts with strict anti-hallucination constraints, calls the LLM completion service,
and compiles verified source citations.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat_service import ChatService
from app.config import Settings, get_settings
from app.exceptions import LLMError
from app.llm_client import OpenAIClient
from app.models.workspace import Workspace
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.schemas.rag import RAGQueryRequest, RAGResponse, RAGSourceCitation
from app.services.vector_search_service import SearchResult, VectorSearchService

logger = logging.getLogger(__name__)


def _format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize a named Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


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
    ) -> list[ChatMessage]:
        """Construct a grounded prompt with strict anti-hallucination rules.

        If retrieved_chunks is empty, instructs the LLM to state clearly that no
        relevant information was found in the workspace documents.
        If retrieved_chunks is present, provides formatted context sources and
        instructs the LLM to attribute facts referencing context passages (e.g., [Source 1]).
        """
        if not retrieved_chunks:
            system_prompt = (
                "You are an AI knowledge assistant answering questions based strictly on the "
                "user's workspace documents.\n"
                "No relevant documents or information were found in the workspace for this query.\n"
                "State clearly and honestly that no relevant information was found in the workspace "
                "documents to answer the question, and politely decline to speculate."
            )
            return [
                ChatMessage(role="system", content=system_prompt),
                ChatMessage(role="user", content=question),
            ]

        # Format context sources with verifiable identifiers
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

        return [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=question),
        ]

    async def prepare_rag_context(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        request: RAGQueryRequest,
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

        messages = self.build_grounded_prompt(request.question, retrieved_chunks)
        sources = [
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
        return sources, messages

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
        """Execute the end-to-end RAG pipeline for a workspace.

        1. Validates that the workspace exists (raises 404 if missing).
        2. Retrieves relevant chunks via VectorSearchService.
        3. Constructs a grounded prompt.
        4. Synthesizes an answer via ChatService.
        5. Compiles verified citations and usage telemetry into a RAGResponse.
        """
        sources, messages = await self.prepare_rag_context(
            session=session,
            workspace_id=workspace_id,
            request=request,
        )
        chat_request = self._build_chat_request(messages, request)
        chat_response = await self.chat_service.complete(chat_request)

        return RAGResponse(
            answer=chat_response.message,
            sources=sources,
            model=chat_response.model,
            usage=chat_response.usage,
            context_found=len(sources) > 0,
        )

    async def stream_rag_events(
        self,
        sources: list[RAGSourceCitation],
        messages: list[ChatMessage],
        request: RAGQueryRequest,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE frames for pre-retrieved RAG sources and streamed LLM tokens."""
        sources_payload = [source.model_dump(mode="json") for source in sources]
        yield _format_sse_event("sources", {"sources": sources_payload})

        chat_request = self._build_chat_request(messages, request)
        try:
            async for token in self.chat_service.stream(chat_request):
                yield _format_sse_event("token", {"token": token})
            yield _format_sse_event("done", {"finish_reason": "stop"})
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
        """Execute retrieval and stream grounded RAG answer events as SSE frames."""
        sources, messages = await self.prepare_rag_context(
            session=session,
            workspace_id=workspace_id,
            request=request,
        )
        async for frame in self.stream_rag_events(
            sources=sources,
            messages=messages,
            request=request,
        ):
            yield frame
