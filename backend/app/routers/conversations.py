"""Conversation and ChatMessage REST API router."""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.dependencies import (
    get_authorized_conversation,
    get_authorized_workspace,
    get_current_active_user,
)
from app.models.user import User
from app.schemas.conversation import (
    ChatMessageRead,
    ConversationCreate,
    ConversationDetailRead,
    ConversationRead,
    ConversationUpdate,
)
from app.services import conversation_service

router = APIRouter(
    prefix="/conversations",
    tags=["conversations"],
)


@router.post(
    "",
    response_model=ConversationRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation",
)
async def create_conversation(
    payload: ConversationCreate,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> ConversationRead:
    """Create a conversation optionally scoped to a workspace."""
    if payload.workspace_id is not None:
        await get_authorized_workspace(payload.workspace_id, session, current_user)
    conversation = await conversation_service.create_conversation(
        db=session,
        title=payload.title,
        workspace_id=payload.workspace_id,
        owner_id=current_user.id,
    )
    return ConversationRead.model_validate(conversation)


@router.get(
    "",
    response_model=list[ConversationRead],
    status_code=status.HTTP_200_OK,
    summary="List conversations",
)
async def list_conversations(
    workspace_id: Optional[uuid.UUID] = Query(
        default=None,
        description="Optional workspace UUID to filter conversations.",
    ),
    limit: int = Query(default=50, ge=1, le=100, description="Maximum items to return"),
    offset: int = Query(default=0, ge=0, description="Number of items to skip"),
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> list[ConversationRead]:
    """List conversations ordered by most recently updated."""
    if workspace_id is not None:
        await get_authorized_workspace(workspace_id, session, current_user)
    conversations = await conversation_service.list_conversations(
        db=session,
        workspace_id=workspace_id,
        limit=limit,
        offset=offset,
        owner_id=current_user.id,
        is_admin=(current_user.role == "admin"),
    )
    return [ConversationRead.model_validate(conv) for conv in conversations]


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailRead,
    status_code=status.HTTP_200_OK,
    summary="Retrieve conversation with full message history",
)
async def get_conversation(
    conversation_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> ConversationDetailRead:
    """Retrieve conversation metadata along with ordered chat messages."""
    conversation = await get_authorized_conversation(
        conversation_id, session, current_user, include_messages=True
    )
    return ConversationDetailRead.model_validate(conversation)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationRead,
    status_code=status.HTTP_200_OK,
    summary="Update conversation metadata",
)
async def update_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationUpdate,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> ConversationRead:
    """Update a conversation's title."""
    conversation = await get_authorized_conversation(
        conversation_id, session, current_user, require_write=True
    )
    if payload.title is not None:
        conversation = await conversation_service.update_conversation_title(
            db=session,
            conversation_id=conversation_id,
            title=payload.title,
        )
    return ConversationRead.model_validate(conversation)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Delete a conversation and cascade-delete all of its messages."""
    await get_authorized_conversation(
        conversation_id, session, current_user, require_write=True
    )
    await conversation_service.delete_conversation(
        db=session,
        conversation_id=conversation_id,
    )


@router.get(
    "/{conversation_id}/messages",
    response_model=list[ChatMessageRead],
    status_code=status.HTTP_200_OK,
    summary="List messages for a conversation",
)
async def list_conversation_messages(
    conversation_id: uuid.UUID,
    limit: int = Query(default=100, ge=1, le=500, description="Maximum messages to return"),
    session: AsyncSession = Depends(get_db_session),
    current_user: User = Depends(get_current_active_user),
) -> list[ChatMessageRead]:
    """Retrieve messages for a conversation in ascending chronological order."""
    await get_authorized_conversation(conversation_id, session, current_user)
    messages = await conversation_service.get_messages_for_conversation(
        db=session,
        conversation_id=conversation_id,
        limit=limit,
    )
    return [ChatMessageRead.model_validate(msg) for msg in messages]
