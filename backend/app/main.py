"""FastAPI application entry point.

Defines the application instance, dependency wiring, API endpoints,
and exception handlers.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.chat_service import ChatService
from app.config import get_settings
from app.db.session import dispose_engine
from app.dependencies import get_current_active_user
from app.exceptions import (
    LLMAuthenticationError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm_client import OpenAIClient
from app.models.user import User
from app.routers import (
    auth_router,
    conversations_router,
    document_chunks_router,
    documents_router,
    health_router,
    rag_router,
    search_router,
    workspaces_router,
)
from app.routers.documents import set_document_service
from app.routers.rag import set_rag_service
from app.routers.search import set_hybrid_search_service, set_search_service
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorResponse,
)
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_search_service import HybridSearchService
from app.services.metadata_extractor_service import MetadataExtractorService
from app.services.query_planner_service import QueryPlannerService
from app.services.rag_service import RAGService
from app.services.vector_search_service import VectorSearchService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application-scoped singletons (created at startup, torn down at shutdown)
# ---------------------------------------------------------------------------

_chat_service: ChatService | None = None


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Manage application-scoped resources."""
    global _chat_service  # noqa: PLW0603
    settings = get_settings()

    log_level = logging.DEBUG if settings.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    client = OpenAIClient(settings)
    chat_service = ChatService(client)
    embedding_service = EmbeddingService(settings)
    metadata_extractor = MetadataExtractorService(settings=settings, llm_client=client)
    document_service = DocumentService(
        embedding_service=embedding_service,
        metadata_extractor=metadata_extractor,
    )
    search_service = VectorSearchService(embedding_service=embedding_service)
    hybrid_search_service = HybridSearchService(
        vector_search_service=search_service,
        settings=settings,
    )
    query_planner_service = QueryPlannerService(
        settings=settings,
        llm_client=client,
    )
    rag_service = RAGService(
        vector_search_service=search_service,
        chat_service=chat_service,
        settings=settings,
        hybrid_search_service=hybrid_search_service,
        query_planner_service=query_planner_service,
    )

    _chat_service = chat_service
    set_document_service(document_service)
    set_search_service(search_service)
    set_hybrid_search_service(hybrid_search_service)
    set_rag_service(rag_service)

    logger.info(
        "LLM client initialised — model=%s, base_url=%s, timeout=%.0fs, retries=%d",
        settings.openai_model,
        settings.openai_base_url,
        settings.openai_timeout_seconds,
        settings.openai_max_retries,
    )
    try:
        yield
    finally:
        _chat_service = None
        set_document_service(None)
        set_search_service(None)
        set_hybrid_search_service(None)
        set_rag_service(None)
        await metadata_extractor.close()
        await client.close()
        await embedding_service.close()
        await dispose_engine()
        logger.info("Application shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

settings = get_settings()

app = FastAPI(
    title="AI Knowledge Platform Backend",
    version=settings.app_version,
    description="Backend API for the AI Knowledge Platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept", "Cache-Control"],
    expose_headers=["X-Conversation-Id"],
)
app.include_router(health_router)
app.include_router(auth_router)
app.include_router(workspaces_router)
app.include_router(documents_router)
app.include_router(document_chunks_router)
app.include_router(search_router)
app.include_router(rag_router)
app.include_router(conversations_router)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def _get_chat_service() -> ChatService:
    """FastAPI dependency that returns the application ChatService."""
    if _chat_service is None:
        raise HTTPException(
            status_code=503,
            detail="LLM service not available. The application may still be starting.",
        )
    return _chat_service


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


@app.exception_handler(LLMAuthenticationError)
async def _handle_auth_error(
    request: Request, exc: LLMAuthenticationError
) -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content=ErrorResponse(error=str(exc), detail=exc.detail).model_dump(),
    )


@app.exception_handler(LLMRateLimitError)
async def _handle_rate_limit(
    request: Request, exc: LLMRateLimitError
) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content=ErrorResponse(error=str(exc), detail=exc.detail).model_dump(),
    )


@app.exception_handler(LLMTimeoutError)
async def _handle_timeout(
    request: Request, exc: LLMTimeoutError
) -> JSONResponse:
    return JSONResponse(
        status_code=504,
        content=ErrorResponse(error=str(exc), detail=exc.detail).model_dump(),
    )


@app.exception_handler(LLMInvalidRequestError)
async def _handle_invalid_request(
    request: Request, exc: LLMInvalidRequestError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(error=str(exc), detail=exc.detail).model_dump(),
    )


@app.exception_handler(LLMError)
async def _handle_llm_error(
    request: Request, exc: LLMError
) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content=ErrorResponse(error=str(exc), detail=exc.detail).model_dump(),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Authentication error"},
        422: {"model": ErrorResponse, "description": "Invalid request"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "Provider error"},
        504: {"model": ErrorResponse, "description": "Provider timeout"},
    },
)
async def create_chat_completion(
    body: ChatCompletionRequest,
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(_get_chat_service),
) -> ChatCompletionResponse:
    """Generate a chat completion via the configured LLM provider.

    Accepts a list of conversation messages and returns the assistant's
    response along with model identification and token usage.
    """
    return await service.complete(body)
