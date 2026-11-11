"""Search REST API router for workspace hybrid, semantic, and lexical search."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.dependencies import get_authorized_workspace, get_current_active_user
from app.models.user import User
from app.schemas.search import (
    VectorSearchRequest,
    VectorSearchResponse,
    VectorSearchResultItem,
)
from app.services.hybrid_search_service import ALLOWED_SEARCH_MODES, HybridSearchService
from app.services.vector_search_service import VectorSearchService

router = APIRouter(
    prefix="/workspaces/{workspace_id}/search",
    tags=["search"],
)

_search_service: VectorSearchService | None = None
_hybrid_search_service: HybridSearchService | None = None


def get_search_service() -> VectorSearchService:
    """Dependency provider for VectorSearchService."""
    global _search_service
    if _search_service is None:
        _search_service = VectorSearchService()
    return _search_service


def set_search_service(service: VectorSearchService | None) -> None:
    """Configure or clear the application-scoped VectorSearchService."""
    global _search_service, _hybrid_search_service
    _search_service = service
    if service is None:
        _hybrid_search_service = None


def get_hybrid_search_service() -> HybridSearchService:
    """Dependency provider for HybridSearchService."""
    global _hybrid_search_service
    if _hybrid_search_service is None:
        _hybrid_search_service = HybridSearchService(
            vector_search_service=get_search_service()
        )
    return _hybrid_search_service


def set_hybrid_search_service(service: HybridSearchService | None) -> None:
    """Configure or clear the application-scoped HybridSearchService."""
    global _hybrid_search_service
    _hybrid_search_service = service


@router.post(
    "",
    response_model=VectorSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search document chunks within a workspace",
)
async def search_workspace_chunks(
    workspace_id: uuid.UUID,
    body: VectorSearchRequest,
    session: AsyncSession = Depends(get_db_session),
    service: HybridSearchService = Depends(get_hybrid_search_service),
    current_user: User = Depends(get_current_active_user),
) -> VectorSearchResponse:
    """Execute hybrid, semantic, or lexical search across indexed workspace documents."""
    await get_authorized_workspace(workspace_id, session, current_user)
    resolved_mode = (
        body.search_mode
        if "search_mode" in body.model_fields_set
        else service.settings.hybrid_search_default_mode
    )
    if resolved_mode not in ALLOWED_SEARCH_MODES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Invalid search_mode '{resolved_mode}'. "
                f"Allowed values: {sorted(ALLOWED_SEARCH_MODES)}."
            ),
        )

    results = await service.search(
        workspace_id=workspace_id,
        query=body.query,
        top_k=body.top_k,
        search_mode=resolved_mode,
        score_threshold=body.score_threshold,
        session=session,
    )

    items = [
        VectorSearchResultItem(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            document_name=r["document_name"],
            content=r["content"],
            similarity_score=r["similarity_score"],
            chunk_index=r["chunk_index"],
            match_type=r.get("match_type"),
            combined_score=r.get("combined_score"),
            dense_score=r.get("dense_score"),
            lexical_score=r.get("lexical_score"),
            dense_rank=r.get("dense_rank"),
            lexical_rank=r.get("lexical_rank"),
            metadata_json=r.get("metadata_json"),
        )
        for r in results
    ]

    return VectorSearchResponse(
        workspace_id=workspace_id,
        query=body.query,
        search_mode=resolved_mode,  # type: ignore[arg-type]
        results=items,
        total_results=len(items),
    )
