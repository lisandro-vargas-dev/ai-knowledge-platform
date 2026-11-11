"""Routers package initialization."""

from __future__ import annotations

from app.routers.auth import router as auth_router
from app.routers.conversations import router as conversations_router
from app.routers.documents import document_chunks_router
from app.routers.documents import router as documents_router
from app.routers.health import router as health_router
from app.routers.rag import router as rag_router
from app.routers.search import router as search_router
from app.routers.workspaces import router as workspaces_router

__all__ = [
    "auth_router",
    "conversations_router",
    "document_chunks_router",
    "documents_router",
    "health_router",
    "rag_router",
    "search_router",
    "workspaces_router",
]
