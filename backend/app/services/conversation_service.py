"""Conversation persistence and sliding-window memory service."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.models.conversation import ChatMessage, Conversation
from app.models.workspace import Workspace

DEFAULT_CONVERSATION_TITLE = "New Conversation"
VALID_MESSAGE_ROLES = frozenset({"user", "assistant", "system"})


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes (e.g. from SQLite) to UTC-aware datetimes."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


async def create_conversation(
    db: AsyncSession,
    title: str | None = None,
    workspace_id: uuid.UUID | None = None,
    owner_id: uuid.UUID | None = None,
) -> Conversation:
    """Create and persist a new conversation, validating workspace if provided."""
    if workspace_id is not None:
        workspace = await db.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

    clean_title = (title or "").strip()[:255] or DEFAULT_CONVERSATION_TITLE
    now = datetime.now(timezone.utc)

    conversation = Conversation(
        title=clean_title,
        workspace_id=workspace_id,
        owner_id=owner_id,
        created_at=now,
        updated_at=now,
    )
    db.add(conversation)
    await db.flush()
    await db.refresh(conversation)
    return conversation


async def get_conversation_record(
    db: AsyncSession,
    conversation_id: uuid.UUID,
) -> Conversation:
    """Retrieve a conversation row without loading its message collection, or raise 404."""
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return conversation


async def get_conversation(
    db: AsyncSession,
    conversation_id: uuid.UUID,
) -> Conversation:
    """Retrieve a conversation with eager-loaded messages, or raise 404."""
    stmt = (
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .where(Conversation.id == conversation_id)
    )
    result = await db.execute(stmt)
    conversation = result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return conversation


async def list_conversations(
    db: AsyncSession,
    workspace_id: uuid.UUID | None = None,
    limit: int = 50,
    offset: int = 0,
    owner_id: uuid.UUID | None = None,
    is_admin: bool = False,
) -> list[Conversation]:
    """List conversations ordered by most recently updated."""
    stmt = select(Conversation)
    if workspace_id is not None:
        stmt = stmt.where(Conversation.workspace_id == workspace_id)

    if owner_id is not None and not is_admin:
        allow_legacy = bool(get_settings().allow_legacy_unowned_access)
        if allow_legacy:
            owner_ok = or_(
                Conversation.owner_id == owner_id,
                Conversation.owner_id.is_(None),
            )
            workspace_ok = or_(
                Conversation.workspace_id.is_(None),
                Workspace.owner_id == owner_id,
                Workspace.owner_id.is_(None),
            )
        else:
            owner_ok = Conversation.owner_id == owner_id
            workspace_ok = or_(
                Conversation.workspace_id.is_(None),
                Workspace.owner_id == owner_id,
            )
        stmt = stmt.outerjoin(
            Workspace, Conversation.workspace_id == Workspace.id
        ).where(and_(owner_ok, workspace_ok))

    stmt = (
        stmt.order_by(
            Conversation.updated_at.desc(),
            Conversation.created_at.desc(),
            Conversation.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def update_conversation_title(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    title: str,
) -> Conversation:
    """Update a conversation's title and bump updated_at."""
    conversation = await get_conversation_record(db, conversation_id)
    clean_title = title.strip()[:255]
    if not clean_title:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Conversation title must not be empty.",
        )

    now = datetime.now(timezone.utc)
    prev_updated = _ensure_utc(conversation.updated_at)
    conversation.title = clean_title
    conversation.updated_at = (
        now if now > prev_updated else prev_updated + timedelta(microseconds=1)
    )
    await db.flush()
    await db.refresh(conversation)
    return conversation


async def auto_title_conversation(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    first_prompt: str,
) -> Conversation:
    """Set title to the first 40 characters of first_prompt if still default."""
    conversation = await get_conversation_record(db, conversation_id)
    if conversation.title == DEFAULT_CONVERSATION_TITLE:
        snippet = first_prompt.strip()[:40]
        if snippet:
            now = datetime.now(timezone.utc)
            prev_updated = _ensure_utc(conversation.updated_at)
            conversation.title = snippet
            conversation.updated_at = (
                now if now > prev_updated else prev_updated + timedelta(microseconds=1)
            )
            await db.flush()
            await db.refresh(conversation)
    return conversation


async def delete_conversation(
    db: AsyncSession,
    conversation_id: uuid.UUID,
) -> None:
    """Delete a conversation and cascade-delete its messages."""
    conversation = await get_conversation_record(db, conversation_id)
    await db.delete(conversation)
    await db.flush()


async def get_messages_for_conversation(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    limit: int = 100,
) -> list[ChatMessage]:
    """Return messages for a conversation in ascending chronological order."""
    await get_conversation_record(db, conversation_id)
    if limit <= 0:
        return []

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        .limit(limit)
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_recent_history(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    limit: int = 10,
) -> list[dict[str, str]]:
    """Return the last N messages as role/content dicts in chronological order."""
    await get_conversation_record(db, conversation_id)
    if limit <= 0:
        return []

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(limit)
    )
    rows = list((await db.execute(stmt)).scalars().all())
    rows.reverse()
    return [{"role": message.role, "content": message.content} for message in rows]


async def save_message(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> ChatMessage:
    """Persist a chat message and advance the parent conversation's updated_at."""
    if role not in VALID_MESSAGE_ROLES:
        raise ValueError(
            f"Invalid message role '{role}'. Must be one of {sorted(VALID_MESSAGE_ROLES)}."
        )

    conversation = await db.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )

    latest_ts_stmt = select(func.max(ChatMessage.created_at)).where(
        ChatMessage.conversation_id == conversation_id
    )
    latest_ts = (await db.execute(latest_ts_stmt)).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if latest_ts is not None:
        latest_utc = _ensure_utc(latest_ts)
        if now <= latest_utc:
            now = latest_utc + timedelta(microseconds=1)

    message = ChatMessage(
        conversation_id=conversation_id,
        role=role,
        content=content,
        citations=citations,
        metrics=metrics,
        created_at=now,
    )
    db.add(message)

    prev_updated = _ensure_utc(conversation.updated_at)
    conversation.updated_at = (
        now if now > prev_updated else prev_updated + timedelta(microseconds=1)
    )

    await db.flush()
    await db.refresh(message)
    return message
