"""RAG REST API router for grounded workspace question answering."""

from __future__ import annotations

import inspect
import logging
import uuid
from typing import Any

import anyio
from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.dependencies import (
    get_authorized_conversation,
    get_authorized_workspace,
    get_current_active_user,
)
from app.models.user import User
from app.schemas.rag import RAGQueryRequest, RAGResponse
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class _SafeStreamingResponse(StreamingResponse):
    """StreamingResponse that deterministically closes its async body iterator on disconnect."""

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                with anyio.CancelScope(shield=True):
                    try:
                        close_res = aclose()
                        if inspect.isawaitable(close_res):
                            await close_res
                    except Exception:
                        logger.debug(
                            "Ignoring error closing SSE body iterator", exc_info=True
                        )

router = APIRouter(
    prefix="/workspaces/{workspace_id}/rag",
    tags=["rag"],
)

_rag_service: RAGService | None = None


def get_rag_service() -> RAGService:
    """Dependency provider for RAGService."""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


def set_rag_service(service: RAGService | None) -> None:
    """Configure or clear the application-scoped RAGService."""
    global _rag_service
    _rag_service = service


@router.post(
    "",
    response_model=RAGResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question grounded in workspace documents (RAG)",
)
async def query_workspace_rag(
    workspace_id: uuid.UUID,
    body: RAGQueryRequest,
    session: AsyncSession = Depends(get_db_session),
    service: RAGService = Depends(get_rag_service),
    current_user: User = Depends(get_current_active_user),
) -> RAGResponse:
    """Execute grounded question answering over indexed workspace documents."""
    await get_authorized_workspace(workspace_id, session, current_user)
    if body.conversation_id is not None:
        await get_authorized_conversation(body.conversation_id, session, current_user)
    search_mode = body.search_mode if "search_mode" in body.model_fields_set else None
    return await service.answer_question(
        session=session,
        workspace_id=workspace_id,
        request=body,
        search_mode=search_mode,
    )


@router.post(
    "/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream a grounded answer over workspace documents (SSE)",
)
async def stream_workspace_rag(
    workspace_id: uuid.UUID,
    body: RAGQueryRequest,
    session: AsyncSession = Depends(get_db_session),
    service: RAGService = Depends(get_rag_service),
    current_user: User = Depends(get_current_active_user),
) -> StreamingResponse:
    """Stream grounded workspace question answering as Server-Sent Events (SSE)."""
    await get_authorized_workspace(workspace_id, session, current_user)
    if body.conversation_id is not None:
        await get_authorized_conversation(body.conversation_id, session, current_user)
    search_mode = body.search_mode if "search_mode" in body.model_fields_set else None
    (
        conversation_id,
        sources,
        messages,
        session_factory,
        retrieval_metrics,
        pipeline_start,
    ) = await service.prepare_rag_stream_with_telemetry(
        session=session,
        workspace_id=workspace_id,
        request=body,
        search_mode=search_mode,
        owner_id=current_user.id,
    )
    return _SafeStreamingResponse(
        service.stream_rag_events(
            sources=sources,
            messages=messages,
            request=body,
            conversation_id=conversation_id,
            user_prompt=body.question,
            session_factory=session_factory,
            retrieval_metrics=retrieval_metrics,
            pipeline_start=pipeline_start,
        ),
        media_type="text/event-stream",
        headers={**SSE_HEADERS, "X-Conversation-Id": str(conversation_id)},
    )
