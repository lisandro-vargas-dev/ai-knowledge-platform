"""Integration tests for API endpoints — /health and /chat/completions.

Uses FastAPI's TestClient with mocked LLM dependencies so that
no real provider calls are made.
"""

from __future__ import annotations

from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import app.main as main_module
from app.chat_service import ChatService
from app.config import Settings
from app.db.session import get_db_session
from app.dependencies import get_current_active_user
from app.exceptions import (
    LLMAuthenticationError,
    LLMInvalidRequestError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm_client import OpenAIClient
from app.main import app
from app.models.user import User


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fake_completion(
    content: str = "Mock response",
    model: str = "gpt-4o-mini",
) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-api-test",
        created=1700000000,
        model=model,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=content),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-test",
        openai_model="gpt-4o-mini",
        openai_timeout_seconds=10.0,
        openai_max_retries=0,
    )


@pytest.fixture()
def mock_service():
    """Yield a mock ChatService injected into the app module."""
    mock_client = MagicMock(spec=OpenAIClient)
    mock_client.create_chat_completion = AsyncMock()
    service = ChatService(mock_client)

    original = main_module._chat_service
    main_module._chat_service = service
    yield service, mock_client
    main_module._chat_service = original


@pytest.fixture()
def client():
    """Create a TestClient with isolated auth and in-memory DB overrides."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    async def _override_get_db_session() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    dummy_user = User(
        id=uuid.uuid4(),
        email="api-client@example.com",
        hashed_password="not-used-in-mock-test",
        role="user",
        is_active=True,
    )
    app.dependency_overrides[get_current_active_user] = lambda: dummy_user
    app.dependency_overrides[get_db_session] = _override_get_db_session
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.pop(get_current_active_user, None)
        app.dependency_overrides.pop(get_db_session, None)


# ---------------------------------------------------------------------------
# /health — active diagnostic contract
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Ensure /health returns the active diagnostic payload and has no duplicate routes."""

    def test_health_returns_ok(self, client) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "healthy"
        assert payload["version"] == "1.0.0"
        assert payload["database"]["status"] == "connected"
        assert payload["database"]["dialect"] == "sqlite"

    def test_no_duplicate_api_routes_registered(self) -> None:
        schema = app.openapi()
        seen: set[tuple[str, str]] = set()
        for path, ops in schema["paths"].items():
            for method in ops:
                key = (method.lower(), path)
                assert key not in seen, f"Duplicate route detected: {key}"
                seen.add(key)
        assert ("get", "/health") in seen
        assert ("post", "/workspaces/{workspace_id}/documents/upload") in seen
        assert ("post", "/workspaces/{workspace_id}/rag/stream") in seen


# ---------------------------------------------------------------------------
# POST /chat/completions — happy path
# ---------------------------------------------------------------------------


class TestChatCompletionEndpoint:
    """Test the chat completion endpoint with mocked LLM client."""

    def test_successful_completion(self, client, mock_service) -> None:
        service, mock_client = mock_service
        mock_client.create_chat_completion.return_value = _fake_completion(
            "Test answer"
        )

        response = client.post(
            "/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["message"] == "Test answer"
        assert body["model"] == "gpt-4o-mini"
        assert body["usage"]["total_tokens"] == 15

    def test_completion_with_overrides(self, client, mock_service) -> None:
        service, mock_client = mock_service
        mock_client.create_chat_completion.return_value = _fake_completion(
            "Custom", model="gpt-4o"
        )

        response = client.post(
            "/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "model": "gpt-4o",
                "temperature": 0.1,
                "max_tokens": 100,
            },
        )

        assert response.status_code == 200
        call_kwargs = mock_client.create_chat_completion.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.1
        assert call_kwargs["max_tokens"] == 100

    def test_multi_message_conversation(self, client, mock_service) -> None:
        service, mock_client = mock_service
        mock_client.create_chat_completion.return_value = _fake_completion(
            "Follow-up answer"
        )

        response = client.post(
            "/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "What is Python?"},
                    {"role": "assistant", "content": "Python is a language."},
                    {"role": "user", "content": "Tell me more."},
                ],
            },
        )

        assert response.status_code == 200
        assert response.json()["message"] == "Follow-up answer"


# ---------------------------------------------------------------------------
# POST /chat/completions — validation errors
# ---------------------------------------------------------------------------


class TestChatCompletionValidation:
    """Test request validation."""

    def test_empty_messages_rejected(self, client, mock_service) -> None:
        response = client.post(
            "/chat/completions",
            json={"messages": []},
        )
        assert response.status_code == 422

    def test_missing_messages_rejected(self, client, mock_service) -> None:
        response = client.post(
            "/chat/completions",
            json={},
        )
        assert response.status_code == 422

    def test_invalid_role_rejected(self, client, mock_service) -> None:
        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "hacker", "content": "hi"}]},
        )
        assert response.status_code == 422

    def test_empty_content_rejected(self, client, mock_service) -> None:
        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": ""}]},
        )
        assert response.status_code == 422

    def test_temperature_too_high(self, client, mock_service) -> None:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 5.0,
            },
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# POST /chat/completions — error handling
# ---------------------------------------------------------------------------


class TestChatCompletionErrors:
    """Verify that LLM exceptions are translated to correct HTTP responses."""

    def test_auth_error_returns_401(self, client, mock_service) -> None:
        _, mock_client = mock_service
        mock_client.create_chat_completion.side_effect = LLMAuthenticationError(
            "Invalid API key"
        )

        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 401
        assert "Invalid API key" in response.json()["error"]

    def test_rate_limit_returns_429(self, client, mock_service) -> None:
        _, mock_client = mock_service
        mock_client.create_chat_completion.side_effect = LLMRateLimitError(
            "Rate limit exceeded"
        )

        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 429

    def test_timeout_returns_504(self, client, mock_service) -> None:
        _, mock_client = mock_service
        mock_client.create_chat_completion.side_effect = LLMTimeoutError(
            "Timed out"
        )

        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 504

    def test_invalid_request_returns_422(self, client, mock_service) -> None:
        _, mock_client = mock_service
        mock_client.create_chat_completion.side_effect = LLMInvalidRequestError(
            "Bad model"
        )

        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 422

    def test_provider_error_returns_502(self, client, mock_service) -> None:
        _, mock_client = mock_service
        mock_client.create_chat_completion.side_effect = LLMProviderError(
            "Server error"
        )

        response = client.post(
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 502
        assert "Server error" in response.json()["error"]


# ---------------------------------------------------------------------------
# Application lifespan startup & resource teardown
# ---------------------------------------------------------------------------


class TestAppLifespan:
    """Verify application lifespan initializes and cleanly closes async clients."""

    def test_lifespan_initializes_and_closes_async_clients(self) -> None:
        from app.routers import documents as documents_router
        from app.routers import rag as rag_router
        from app.routers import search as search_router
        from app.services.embedding_service import EmbeddingService

        orig_llm_close = OpenAIClient.close
        orig_emb_close = EmbeddingService.close
        llm_close_calls = 0
        emb_close_calls = 0

        async def _tracked_llm_close(self_client: OpenAIClient) -> None:
            nonlocal llm_close_calls
            llm_close_calls += 1
            await orig_llm_close(self_client)

        async def _tracked_emb_close(self_service: EmbeddingService) -> None:
            nonlocal emb_close_calls
            emb_close_calls += 1
            await orig_emb_close(self_service)

        engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )

        async def _override_get_db_session() -> AsyncGenerator[AsyncSession, None]:
            async with session_factory() as session:
                yield session

        app.dependency_overrides[get_db_session] = _override_get_db_session
        try:
            with (
                patch.object(OpenAIClient, "close", autospec=True, side_effect=_tracked_llm_close),
                patch.object(EmbeddingService, "close", autospec=True, side_effect=_tracked_emb_close),
            ):
                with TestClient(app) as lifespan_client:
                    assert main_module._chat_service is not None
                    doc_svc = documents_router.get_document_service()
                    search_svc = search_router.get_search_service()
                    rag_svc = rag_router.get_rag_service()
                    assert doc_svc.embedding_service is search_svc.embedding_service
                    assert rag_svc.vector_search_service is search_svc
                    assert rag_svc.chat_service is main_module._chat_service
                    res = lifespan_client.get("/health")
                    assert res.status_code == 200
                    assert res.json()["status"] == "healthy"
        finally:
            app.dependency_overrides.pop(get_db_session, None)

        assert llm_close_calls == 1
        assert emb_close_calls == 1
        assert main_module._chat_service is None
        assert documents_router._document_service is None
        assert search_router._search_service is None
        assert rag_router._rag_service is None
