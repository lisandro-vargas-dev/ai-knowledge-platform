"""Schemas package re-exporting all API models."""

from __future__ import annotations

from app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ErrorResponse,
    UsageInfo,
)
from app.schemas.conversation import (
    ChatMessageRead,
    ConversationCreate,
    ConversationDetailRead,
    ConversationRead,
    ConversationUpdate,
)
from app.schemas.document import (
    DocumentChunkItemRead,
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentChunksResponse,
    DocumentCreate,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentRead,
    DocumentResponse,
)
from app.schemas.rag import (
    RAGQueryRequest,
    RAGResponse,
    RAGSourceCitation,
)
from app.schemas.search import (
    VectorSearchRequest,
    VectorSearchResponse,
    VectorSearchResultItem,
)
from app.schemas.workspace import (
    WorkspaceCreate,
    WorkspaceListResponse,
    WorkspaceResponse,
    WorkspaceUpdate,
)

__all__ = [
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "ChatMessageRead",
    "ConversationCreate",
    "ConversationDetailRead",
    "ConversationRead",
    "ConversationUpdate",
    "DocumentChunkItemRead",
    "DocumentChunkListResponse",
    "DocumentChunkResponse",
    "DocumentChunksResponse",
    "DocumentCreate",
    "DocumentDetailResponse",
    "DocumentListResponse",
    "DocumentRead",
    "DocumentResponse",
    "ErrorResponse",
    "RAGQueryRequest",
    "RAGResponse",
    "RAGSourceCitation",
    "UsageInfo",
    "VectorSearchRequest",
    "VectorSearchResponse",
    "VectorSearchResultItem",
    "WorkspaceCreate",
    "WorkspaceListResponse",
    "WorkspaceResponse",
    "WorkspaceUpdate",
]
