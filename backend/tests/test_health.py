"""Tests for active infrastructure healthcheck diagnostics and CORS headers."""

from __future__ import annotations

from datetime import datetime
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db_session
from app.main import app


@pytest.mark.anyio
async def test_health_endpoint_returns_diagnostics_against_test_db(
    raw_async_client: AsyncClient,
) -> None:
    """Verify GET /health returns HTTP 200 with full SQLite diagnostic payload."""
    response = await raw_async_client.get("/health")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["version"] == "1.0.0"
    assert payload["environment"] == get_settings().environment
    assert payload["timestamp"].endswith("Z")
    # Ensure timestamp is valid UTC ISO-8601
    datetime.fromisoformat(payload["timestamp"].replace("Z", "+00:00"))
    assert payload["database"] == {
        "status": "connected",
        "dialect": "sqlite",
        "vector_extension": "sqlite_fallback",
    }
    assert "detail" not in payload
    assert "error" not in payload["database"]


@pytest.mark.anyio
async def test_health_endpoint_reports_pgvector_on_postgresql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /health inspects pg_extension for pgvector version on PostgreSQL."""
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv(
        "JWT_SECRET_KEY",
        "test-production-jwt-secret-key-at-least-32-chars",
    )
    get_settings.cache_clear()

    mock_bind = MagicMock()
    mock_bind.dialect.name = "postgresql"

    select_one_result = MagicMock()
    pg_ext_result = MagicMock()
    pg_ext_result.first.return_value = ("vector", "0.7.0")

    mock_session = AsyncMock(spec=AsyncSession)
    mock_session.get_bind.return_value = mock_bind
    mock_session.in_transaction.return_value = False
    mock_session.execute = AsyncMock(side_effect=[select_one_result, pg_ext_result])

    async def _override_pg_session() -> AsyncGenerator[AsyncSession, None]:
        yield mock_session

    app.dependency_overrides[get_db_session] = _override_pg_session
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/health")
    finally:
        app.dependency_overrides.pop(get_db_session, None)
        get_settings.cache_clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["version"] == "1.0.0"
    assert payload["environment"] == "production"
    assert payload["database"] == {
        "status": "connected",
        "dialect": "postgresql",
        "vector_extension": "pgvector_0.7.0",
    }


@pytest.mark.anyio
async def test_health_endpoint_returns_503_on_operational_error_without_leaking_secrets(
    raw_async_client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /health returns HTTP 503 with sanitized error on OperationalError."""
    leaked_secret = "supersecret_db_password_987"
    db_error = OperationalError(
        "SELECT 1",
        {},
        Exception(
            f"connection failed for postgresql+asyncpg://postgres:{leaked_secret}@db:5432/ai_knowledge "
            f"password={leaked_secret}"
        ),
    )

    monkeypatch.setattr(db_session, "execute", AsyncMock(side_effect=db_error))

    response = await raw_async_client.get("/health")
    assert response.status_code == 503

    payload = response.json()
    assert payload["status"] == "unhealthy"
    assert payload["version"] == "1.0.0"
    assert payload["database"]["status"] == "disconnected"
    assert payload["database"]["vector_extension"] == "unavailable"
    assert payload["database"]["error"]
    assert payload["detail"]
    assert leaked_secret not in response.text
    assert "***:***@db:5432" in payload["detail"]
    assert "password=***" in payload["detail"]


@pytest.mark.anyio
async def test_health_endpoint_returns_503_on_connection_refusal_and_timeout(
    raw_async_client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /health returns HTTP 503 on ConnectionRefusedError and TimeoutError."""
    monkeypatch.setattr(
        db_session,
        "execute",
        AsyncMock(side_effect=ConnectionRefusedError("Connection refused")),
    )
    refused_resp = await raw_async_client.get("/health")
    assert refused_resp.status_code == 503
    assert refused_resp.json()["status"] == "unhealthy"
    assert "ConnectionRefusedError" in refused_resp.json()["detail"]

    monkeypatch.setattr(
        db_session,
        "execute",
        AsyncMock(side_effect=TimeoutError("Timed out")),
    )
    timeout_resp = await raw_async_client.get("/health")
    assert timeout_resp.status_code == 503
    assert timeout_resp.json()["status"] == "unhealthy"
    assert "timed out" in timeout_resp.json()["detail"].lower()


@pytest.mark.anyio
async def test_cors_headers_for_allowed_origin(raw_async_client: AsyncClient) -> None:
    """Verify that requests from allowed origins receive proper CORS headers."""
    response = await raw_async_client.get(
        "/health",
        headers={"Origin": "http://localhost:5173"},
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_preflight_allows_patch_and_delete() -> None:
    """Verify CORS preflight allows PATCH and DELETE methods for workspace routes."""
    with TestClient(app) as client:
        for method in ("PATCH", "DELETE"):
            response = client.options(
                "/workspaces/00000000-0000-0000-0000-000000000000",
                headers={
                    "Origin": "http://127.0.0.1:5173",
                    "Access-Control-Request-Method": method,
                },
            )
            assert response.status_code == 200
            assert (
                response.headers.get("access-control-allow-origin")
                == "http://127.0.0.1:5173"
            )
            allowed_methods = response.headers.get("access-control-allow-methods", "")
            assert method in allowed_methods


def test_cors_preflight_allows_sse_headers() -> None:
    """Verify CORS preflight allows Accept and Cache-Control headers for SSE streaming."""
    with TestClient(app) as client:
        response = client.options(
            "/chat/completions",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, accept, cache-control",
            },
        )
        assert response.status_code == 200
        assert (
            response.headers.get("access-control-allow-origin")
            == "http://localhost:5173"
        )
        allowed_headers = response.headers.get("access-control-allow-headers", "").lower()
        assert "content-type" in allowed_headers
        assert "accept" in allowed_headers
        assert "cache-control" in allowed_headers
