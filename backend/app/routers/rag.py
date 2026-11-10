"""RAG REST API router for grounded workspace question answering."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.schemas.rag import RAGQueryRequest, RAGResponse
from app.services.rag_service import RAGService

router = APIRouter(
    prefix="/workspaces/{workspace_id}/rag",
    tags=["rag"],
)

_rag_service = RAGService()


def get_rag_service() -> RAGService:
    """Dependency provider for RAGService."""
    return _rag_service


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
) -> RAGResponse:
    """Execute grounded question answering over indexed workspace documents."""
    return await service.answer_question(
        session=session,
        workspace_id=workspace_id,
        request=body,
    )
