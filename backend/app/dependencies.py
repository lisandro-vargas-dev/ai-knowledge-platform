"""FastAPI security dependencies and multi-tenant authorization helpers."""

from __future__ import annotations

import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.security import TokenError, decode_access_token
from app.db.session import get_db_session
from app.models.conversation import Conversation
from app.models.user import User
from app.models.workspace import Workspace
from app.services import conversation_service

bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized(detail: str = "Could not validate credentials.") -> HTTPException:
    """Build a standard 401 HTTPException with Bearer challenge header."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    session: AsyncSession = Depends(get_db_session),
) -> User:
    """Extract and validate a Bearer JWT token and load the corresponding User."""
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise _unauthorized("Authentication required.")

    try:
        payload = decode_access_token(credentials.credentials)
    except TokenError as exc:
        raise _unauthorized(str(exc)) from exc

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub:
        raise _unauthorized("Token missing subject claim.")

    try:
        user_id = uuid.UUID(sub)
    except ValueError as exc:
        raise _unauthorized("Invalid token subject identifier.") from exc

    user = await session.get(User, user_id)
    if user is None:
        raise _unauthorized("User account not found.")
    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Ensure the authenticated user account is active."""
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user account.",
        )
    return current_user


def is_workspace_accessible(workspace: Workspace, user: User) -> bool:
    """Return True if user is admin, owns the workspace, or legacy unowned access is enabled."""
    if user.role == "admin":
        return True
    if workspace.owner_id is None:
        return bool(get_settings().allow_legacy_unowned_access)
    return workspace.owner_id == user.id


async def get_authorized_workspace(
    workspace_id: uuid.UUID,
    session: AsyncSession,
    current_user: User,
    *,
    require_write: bool = False,
) -> Workspace:
    """Fetch workspace by ID and enforce tenant ownership (404 missing, 403 forbidden)."""
    workspace = await session.get(Workspace, workspace_id)
    if workspace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{workspace_id}' not found.",
        )
    if not is_workspace_accessible(workspace, current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this workspace.",
        )
    if require_write and workspace.owner_id is None and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to modify this workspace.",
        )
    return workspace


async def get_authorized_conversation(
    conversation_id: uuid.UUID,
    session: AsyncSession,
    current_user: User,
    *,
    include_messages: bool = False,
    require_write: bool = False,
) -> Conversation:
    """Fetch conversation and enforce owner/workspace tenant isolation."""
    if include_messages:
        conversation = await conversation_service.get_conversation(
            db=session,
            conversation_id=conversation_id,
        )
    else:
        conversation = await conversation_service.get_conversation_record(
            db=session,
            conversation_id=conversation_id,
        )

    if current_user.role == "admin":
        return conversation

    if conversation.owner_id is None:
        if require_write or not get_settings().allow_legacy_unowned_access:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this conversation.",
            )
    elif conversation.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this conversation.",
        )

    if conversation.workspace_id is not None:
        await get_authorized_workspace(
            workspace_id=conversation.workspace_id,
            session=session,
            current_user=current_user,
        )

    return conversation
