"""Pydantic schemas for Conversation and ChatMessage persistence."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.rag import RAGMetrics


class ChatMessageRead(BaseModel):
    """Serialized persisted chat message."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: str
    citations: Optional[list[dict[str, Any]]] = None
    metrics: RAGMetrics | dict[str, Any] | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatMessageDetail(ChatMessageRead):
    """Detailed serialized chat message including citations and telemetry metrics."""


class ConversationCreate(BaseModel):
    """Payload to create a new conversation."""

    title: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Optional title for the conversation. Defaults to 'New Conversation'.",
    )
    workspace_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Optional workspace UUID to associate with the conversation.",
    )


class ConversationUpdate(BaseModel):
    """Payload to update an existing conversation."""

    title: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Updated conversation title.",
    )


class ConversationRead(BaseModel):
    """Serialized conversation metadata."""

    id: uuid.UUID
    workspace_id: Optional[uuid.UUID] = None
    title: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationDetailRead(ConversationRead):
    """Serialized conversation including its ordered chat messages."""

    messages: list[ChatMessageRead] = Field(default_factory=list)
