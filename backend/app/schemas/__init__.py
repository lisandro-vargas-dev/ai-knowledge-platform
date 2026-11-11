"""Schemas package re-exporting all API models."""

from __future__ import annotations

from app.schemas.auth import (
    TokenResponse,
    UserCreate,
    UserLogin,
    UserRead,
)
from app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ErrorResponse,
    UsageInfo,
)
from app.schemas.conversation import (
    ChatMessageDetail,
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
from app.schemas.health import (
    DatabaseHealth,
    HealthResponse,
)
from app.schemas.rag import (
    RAGMetrics,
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
    "ChatMessageDetail",
    "ChatMessageRead",
    "ConversationCreate",
    "ConversationDetailRead",
    "ConversationRead",
    "ConversationUpdate",
    "DatabaseHealth",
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
    "HealthResponse",
    "RAGMetrics",
    "RAGQueryRequest",
    "RAGResponse",
    "RAGSourceCitation",
    "TokenResponse",
    "UsageInfo",
    "UserCreate",
    "UserLogin",
    "UserRead",
    "VectorSearchRequest",
    "VectorSearchResponse",
    "VectorSearchResultItem",
    "WorkspaceCreate",
    "WorkspaceListResponse",
    "WorkspaceResponse",
    "WorkspaceUpdate",
]
