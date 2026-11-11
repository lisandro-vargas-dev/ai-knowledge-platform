"""Pydantic schemas for Workspace domain."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class WorkspaceCreate(BaseModel):
    """Payload to create a new workspace."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Name of the workspace.",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=5000,
        description="Optional description of the workspace.",
    )


class WorkspaceUpdate(BaseModel):
    """Payload to update an existing workspace."""

    name: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Updated name of the workspace.",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=5000,
        description="Updated description of the workspace.",
    )


class WorkspaceResponse(BaseModel):
    """Serialized workspace response."""

    id: uuid.UUID
    owner_id: Optional[uuid.UUID] = None
    name: str
    description: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class WorkspaceListResponse(BaseModel):
    """Paginated list of workspaces."""

    items: list[WorkspaceResponse]
    total: int
    limit: int
    offset: int
