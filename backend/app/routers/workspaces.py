"""Workspace REST API router.

Provides endpoints for creating, listing, retrieving, updating, and deleting
knowledge workspaces.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db_session
from app.dependencies import get_authorized_workspace, get_current_active_user
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.workspace import (
    WorkspaceCreate,
    WorkspaceListResponse,
    WorkspaceResponse,
    WorkspaceUpdate,
)

router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
)


@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new workspace",
)
async def create_workspace(
    payload: WorkspaceCreate,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> Workspace:
    """Create a new workspace owned by the authenticated user."""
    workspace = Workspace(
        name=payload.name,
        description=payload.description,
        owner_id=current_user.id,
    )
    session.add(workspace)
    await session.flush()
    await session.refresh(workspace)
    return workspace


@router.get(
    "",
    response_model=WorkspaceListResponse,
    summary="List workspaces",
)
async def list_workspaces(
    limit: int = Query(default=50, ge=1, le=100, description="Items per page"),
    offset: int = Query(default=0, ge=0, description="Items to skip"),
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> WorkspaceListResponse:
    """List workspaces visible to the authenticated user with pagination."""
    count_query = select(func.count(Workspace.id))
    query = select(Workspace)

    if current_user.role != "admin":
        if get_settings().allow_legacy_unowned_access:
            ownership_filter = or_(
                Workspace.owner_id == current_user.id,
                Workspace.owner_id.is_(None),
            )
        else:
            ownership_filter = Workspace.owner_id == current_user.id
        count_query = count_query.where(ownership_filter)
        query = query.where(ownership_filter)

    total_result = await session.execute(count_query)
    total = total_result.scalar_one()

    query = (
        query.order_by(Workspace.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    result = await session.execute(query)
    items = list(result.scalars().all())

    return WorkspaceListResponse(
        items=[WorkspaceResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    summary="Retrieve workspace by ID",
)
async def get_workspace(
    workspace_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> Workspace:
    """Retrieve an existing workspace by its unique identifier."""
    return await get_authorized_workspace(workspace_id, session, current_user)


@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    summary="Update workspace",
)
async def update_workspace(
    workspace_id: uuid.UUID,
    payload: WorkspaceUpdate,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> Workspace:
    """Update name or description of an existing workspace."""
    workspace = await get_authorized_workspace(
        workspace_id, session, current_user, require_write=True
    )
    if payload.name is not None:
        workspace.name = payload.name
    if payload.description is not None:
        workspace.description = payload.description
    await session.flush()
    await session.refresh(workspace)
    return workspace


@router.delete(
    "/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete workspace",
)
async def delete_workspace(
    workspace_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Delete a workspace and cascade-delete all associated documents."""
    workspace = await get_authorized_workspace(
        workspace_id, session, current_user, require_write=True
    )
    await session.delete(workspace)
    await session.flush()
