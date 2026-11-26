"""Document REST API routers for workspace ingestion and chunk inspection."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Literal, Optional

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
from app.dependencies import get_authorized_workspace, get_current_active_user
from app.models.document import Document
from app.models.user import User
from app.schemas.document import (
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentChunksResponse,
    DocumentListResponse,
    DocumentResponse,
    resolve_content_type,
)
from app.services.document_service import DocumentService

router = APIRouter(
    prefix="/workspaces/{workspace_id}/documents",
    tags=["documents"],
)

document_chunks_router = APIRouter(
    prefix="/documents",
    tags=["documents"],
)

_document_service: DocumentService | None = None
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
UPLOAD_READ_CHUNK_SIZE = 1024 * 1024  # 1 MB
MAX_FILENAME_LENGTH = 255
_FILENAME_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

ALLOWED_MIME_TYPES_BY_EXT: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf", "application/x-pdf", "application/octet-stream"}),
    ".txt": frozenset({"text/plain", "application/octet-stream"}),
    ".md": frozenset(
        {"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"}
    ),
}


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


def _sanitize_upload_filename(raw_filename: str | None) -> str:
    """Normalize uploaded filename to a safe single-segment basename <= 255 chars."""
    if not raw_filename:
        raise HTTPException(
            status_code=422,
            detail="Filename must not be empty.",
        )
    normalized_path = raw_filename.replace("\\", "/")
    basename = Path(normalized_path).name
    clean_name = _FILENAME_CONTROL_CHARS_RE.sub("", basename).strip()
    if not clean_name or clean_name in {".", ".."}:
        raise HTTPException(
            status_code=422,
            detail="Filename must not be empty or a directory traversal reference.",
        )
    if len(clean_name) > MAX_FILENAME_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Filename exceeds the maximum length of {MAX_FILENAME_LENGTH} characters.",
        )
    return clean_name


def _serialize_document(
    document: Document,
    *,
    chunk_count: int = 0,
    file_size_bytes: int = 0,
) -> DocumentResponse:
    """Build a DocumentResponse enriched with calculated metadata."""
    return DocumentResponse(
        id=document.id,
        workspace_id=document.workspace_id,
        filename=document.filename,
        file_type=document.file_type,
        content_type=resolve_content_type(document.file_type),
        content_hash=document.content_hash,
        file_size_bytes=file_size_bytes,
        chunk_count=chunk_count,
        status=document.status,
        error_message=document.error_message,
        created_at=document.created_at,
    )


async def _read_validated_upload(upload: UploadFile) -> tuple[str, bytes]:
    """Validate sanitized filename, MIME type, PDF magic header, and 20 MB size cap."""
    filename = _sanitize_upload_filename(upload.filename)

    ext = Path(filename).suffix.lower()
    if ext in ALLOWED_MIME_TYPES_BY_EXT and upload.content_type:
        normalized_mime = upload.content_type.split(";")[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_MIME_TYPES_BY_EXT[ext]:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported MIME type '{normalized_mime}' for '{filename}'."
                ),
            )

    if upload.size is not None and upload.size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds the maximum allowed size of 20 MB.",
        )

    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await upload.read(UPLOAD_READ_CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Uploaded file exceeds the maximum allowed size of 20 MB.",
            )
        chunks.append(chunk)

    payload = b"".join(chunks)
    if ext == ".pdf" and payload and not payload.lstrip().startswith(b"%PDF-"):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid PDF file '{filename}': missing %PDF- header bytes.",
        )

    return filename, payload


@router.post(
    "/upload",
    response_model=DocumentResponse | list[DocumentResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest one or more documents into a workspace",
)
async def upload_document(
    workspace_id: uuid.UUID,
    file: Optional[list[UploadFile]] = File(default=None),
    files: Optional[list[UploadFile]] = File(default=None),
    on_duplicate: Literal["reject", "replace"] = Query(
        default="reject",
        description="Duplicate content_hash policy: 'reject' (HTTP 409) or 'replace'.",
    ),
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
    current_user: User = Depends(get_current_active_user),
) -> DocumentResponse | list[DocumentResponse]:
    """Upload one or multiple TXT, Markdown, or PDF documents."""
    await get_authorized_workspace(
        workspace_id, session, current_user, require_write=True
    )
    is_batch = files is not None
    uploads: list[UploadFile] = []
    if files:
        uploads.extend(files)
    if file:
        uploads.extend(file)
        if len(file) > 1:
            is_batch = True

    if not uploads:
        raise HTTPException(
            status_code=422,
            detail="At least one file must be uploaded.",
        )

    validated_files: list[tuple[str, bytes]] = []
    for upload in uploads:
        validated_files.append(await _read_validated_upload(upload))

    if len(validated_files) == 1:
        filename, content = validated_files[0]
        document = await service.ingest_document(
            workspace_id=workspace_id,
            filename=filename,
            content=content,
            session=session,
            on_duplicate=on_duplicate,
        )
        chunk_count, _ = await service.get_document_stats(document.id, session)
        single_response = _serialize_document(
            document,
            chunk_count=chunk_count,
            file_size_bytes=len(content),
        )
        return [single_response] if is_batch else single_response

    ingested = await service.ingest_documents(
        workspace_id=workspace_id,
        files=validated_files,
        session=session,
        on_duplicate=on_duplicate,
    )
    return [
        _serialize_document(
            document,
            chunk_count=chunk_count,
            file_size_bytes=size_bytes,
        )
        for document, chunk_count, size_bytes in ingested
    ]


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
    current_user: User = Depends(get_current_active_user),
) -> DocumentListResponse:
    """Retrieve all documents within the specified workspace."""
    await get_authorized_workspace(workspace_id, session, current_user)
    rows, total = await service.list_documents_with_stats(
        workspace_id=workspace_id,
        session=session,
        limit=limit,
        offset=offset,
    )
    items = [
        _serialize_document(
            doc,
            chunk_count=chunk_count,
            file_size_bytes=file_size_bytes,
        )
        for doc, chunk_count, file_size_bytes in rows
    ]
    return DocumentListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Retrieve document details and chunk count",
)
async def get_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
    current_user: User = Depends(get_current_active_user),
) -> DocumentResponse:
    """Retrieve metadata, processing status, and chunk count for a document."""
    await get_authorized_workspace(workspace_id, session, current_user)
    document, _ = await service.get_document(
        workspace_id=workspace_id,
        document_id=document_id,
        session=session,
    )
    chunk_count, file_size_bytes = await service.get_document_stats(document.id, session)
    return _serialize_document(
        document,
        chunk_count=chunk_count,
        file_size_bytes=file_size_bytes,
    )


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunkListResponse,
    summary="List generated chunks for a document",
)
async def get_workspace_document_chunks(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=200, description="Items per page"),
    offset: int = Query(default=0, ge=0, description="Items to skip"),
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
    current_user: User = Depends(get_current_active_user),
) -> DocumentChunkListResponse:
    """Retrieve paginated text chunks belonging to a workspace document."""
    await get_authorized_workspace(workspace_id, session, current_user)
    chunks, total = await service.get_workspace_document_chunks(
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
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Delete a document, cascading deletion to all its chunks."""
    await get_authorized_workspace(
        workspace_id, session, current_user, require_write=True
    )
    await service.delete_document(
        workspace_id=workspace_id,
        document_id=document_id,
        session=session,
    )


@document_chunks_router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="Inspect paginated chunks for a document",
)
async def inspect_document_chunks(
    document_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=200, description="Items per page"),
    offset: int = Query(default=0, ge=0, description="Items to skip"),
    workspace_id: Optional[uuid.UUID] = Query(
        default=None,
        description="Optional workspace ownership check.",
    ),
    session: AsyncSession = Depends(get_db_session),
    service: DocumentService = Depends(get_document_service),
    current_user: User = Depends(get_current_active_user),
) -> DocumentChunksResponse:
    """Return paginated document chunks for inspection without embedding payloads."""
    if workspace_id is not None:
        await get_authorized_workspace(workspace_id, session, current_user)

    document = await session.get(Document, document_id)
    if document is None or (
        workspace_id is not None and document.workspace_id != workspace_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    await get_authorized_workspace(document.workspace_id, session, current_user)
    return await service.get_document_chunks(
        db=session,
        document_id=document_id,
        limit=limit,
        offset=offset,
        workspace_id=workspace_id,
    )
