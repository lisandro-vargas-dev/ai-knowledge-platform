"""Pydantic schemas for Document and DocumentChunk API contracts."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, model_validator

CONTENT_TYPE_BY_FILE_TYPE: dict[str, str] = {
    "pdf": "application/pdf",
    "md": "text/markdown",
    "txt": "text/plain",
}


def resolve_content_type(file_type: str) -> str:
    """Resolve MIME content_type from normalized document file_type."""
    return CONTENT_TYPE_BY_FILE_TYPE.get(
        file_type.lower().lstrip("."),
        "application/octet-stream",
    )


class DocumentResponse(BaseModel):
    """Serialized document response including calculated file metadata."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    filename: str
    file_type: str
    content_type: str = "application/octet-stream"
    content_hash: Optional[str] = None
    file_size_bytes: int = 0
    chunk_count: int = 0
    status: str
    error_message: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="after")
    def _populate_content_type(self) -> "DocumentResponse":
        if self.content_type == "application/octet-stream" and self.file_type:
            self.content_type = resolve_content_type(self.file_type)
        return self


class DocumentListResponse(BaseModel):
    """List of documents in a workspace."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentChunkResponse(BaseModel):
    """Serialized document chunk response."""

    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    char_count: int
    token_count: int
    metadata_json: Optional[dict[str, Any]] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentChunkListResponse(BaseModel):
    """Paginated list of document chunks."""

    items: list[DocumentChunkResponse]
    total: int
    limit: int
    offset: int


class DocumentChunkItemRead(BaseModel):
    """Serialized chunk item for Chunk Inspector."""

    id: uuid.UUID
    chunk_index: int
    content: str
    character_count: int
    has_embedding: bool
    metadata_json: Optional[dict[str, Any]] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentChunksResponse(BaseModel):
    """Paginated chunk inspection response excluding vector embeddings."""

    document_id: uuid.UUID
    filename: str
    total_chunks: int
    limit: int
    offset: int
    chunks: list[DocumentChunkItemRead]
