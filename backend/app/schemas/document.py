"""Pydantic schemas for Document domain."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentCreate(BaseModel):
    """Payload to register a document metadata."""

    filename: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Original name of the uploaded document.",
    )
    file_type: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Extension or MIME type of the document (e.g. pdf, txt, md).",
    )


class DocumentResponse(BaseModel):
    """Serialized document response."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    filename: str
    file_type: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentListResponse(BaseModel):
    """List of documents in a workspace."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int
