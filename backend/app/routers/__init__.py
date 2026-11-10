"""Routers package initialization."""

from __future__ import annotations

from app.routers.documents import router as documents_router
from app.routers.rag import router as rag_router
from app.routers.search import router as search_router
from app.routers.workspaces import router as workspaces_router

__all__ = ["documents_router", "rag_router", "search_router", "workspaces_router"]
