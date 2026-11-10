"""Document REST API router for workspace document ingestion and management."""

from __future__ import annotations

import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.schemas.document import (
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentResponse,
)
from app.services.document_service import DocumentService

router = APIRouter(
    prefix="/workspaces/{workspace_id}/documents",
    tags=["documents"],
)

_document_service: DocumentService | None = None
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
UPLOAD_READ_CHUNK_SIZE = 1024 * 1024  # 1 MB


def get_document_service() -> DocumentService:
    """Dependency provider for DocumentService."""
    global _document_service
    if _document_service is None:
        _document_service = DocumentService()
    return _document_service


def set_document_service(service: DocumentService | None) -> None:
    """Configure or clear the application-scoped DocumentService."""
    global _document_service
    _document_service = service


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document into a workspace",
)
async def upload_document(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Upload a TXT, Markdown, or PDF document.

    Extracts text, generates chunks with overlap, and stores both the document
    record and its chunks.
    """
    if not file.filename:
        raise HTTPException(
            status_code=422,
            detail="Filename must not be empty.",
        )

    if file.size is not None and file.size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds the maximum allowed size of 20 MB.",
        )

    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(UPLOAD_READ_CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Uploaded file exceeds the maximum allowed size of 20 MB.",
            )
        chunks.append(chunk)

    content = b"".join(chunks)
    document = await service.ingest_document(
        workspace_id=workspace_id,
        filename=file.filename,
        content=content,
        session=session,
    )
    return DocumentResponse.model_validate(document)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all documents in a workspace",
)
async def list_documents(
    workspace_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=100, description="Items per page"),
    offset: int = Query(default=0, ge=0, description="Items to skip"),
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Retrieve all documents within the specified workspace."""
    documents, total = await service.list_documents(
        workspace_id=workspace_id,
        session=session,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(d) for d in documents],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Retrieve document details and chunk count",
)
async def get_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
) -> DocumentDetailResponse:
    """Retrieve metadata, processing status, and chunk count for a document."""
    document, chunk_count = await service.get_document(
        workspace_id=workspace_id,
        document_id=document_id,
        session=session,
    )
    doc_dict = DocumentResponse.model_validate(document).model_dump()
    return DocumentDetailResponse(**doc_dict, chunk_count=chunk_count)


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunkListResponse,
    summary="List generated chunks for a document",
)
async def get_document_chunks(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=100, description="Items per page"),
    offset: int = Query(default=0, ge=0, description="Items to skip"),
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
) -> DocumentChunkListResponse:
    """Retrieve paginated text chunks belonging to a document."""
    chunks, total = await service.get_document_chunks(
        workspace_id=workspace_id,
        document_id=document_id,
        session=session,
        limit=limit,
        offset=offset,
    )
    return DocumentChunkListResponse(
        items=[DocumentChunkResponse.model_validate(c) for c in chunks],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its chunks",
)
async def delete_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
) -> None:
    """Delete a document, cascading deletion to all its chunks."""
    await service.delete_document(
        workspace_id=workspace_id,
        document_id=document_id,
        session=session,
    )
