"""Search REST API router for workspace vector similarity search."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.schemas.search import (
    VectorSearchRequest,
    VectorSearchResponse,
    VectorSearchResultItem,
)
from app.services.vector_search_service import VectorSearchService

router = APIRouter(
    prefix="/workspaces/{workspace_id}/search",
    tags=["search"],
)

_search_service: VectorSearchService | None = None


def get_search_service() -> VectorSearchService:
    """Dependency provider for VectorSearchService."""
    global _search_service
    if _search_service is None:
        _search_service = VectorSearchService()
    return _search_service


def set_search_service(service: VectorSearchService | None) -> None:
    """Configure or clear the application-scoped VectorSearchService."""
    global _search_service
    _search_service = service


@router.post(
    "",
    response_model=VectorSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search similar document chunks within a workspace",
)
async def search_workspace_chunks(
    workspace_id: uuid.UUID,
    body: VectorSearchRequest,
    session: AsyncSession = Depends(get_db_session),
    service: VectorSearchService = Depends(get_search_service),
) -> VectorSearchResponse:
    """Execute vector similarity search across indexed documents in a workspace."""
    results = await service.search_similar_chunks(
        session=session,
        workspace_id=workspace_id,
        query_text=body.query,
        top_k=body.top_k,
        score_threshold=body.score_threshold,
    )

    items = [
        VectorSearchResultItem(
            chunk_id=r.chunk_id,
            document_id=r.document_id,
            document_name=r.document_name,
            content=r.content,
            similarity_score=r.similarity_score,
            chunk_index=r.chunk_index,
            metadata_json=r.metadata_json,
        )
        for r in results
    ]

    return VectorSearchResponse(
        workspace_id=workspace_id,
        query=body.query,
        results=items,
        total_results=len(items),
    )
