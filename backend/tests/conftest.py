"""Pytest fixtures for backend tests.

Provides isolated async database engine, session, and async test client
using SQLite in-memory for fast, zero-dependency unit tests.
"""

from __future__ import annotations

import asyncio
import socket
import sys
from typing import AsyncGenerator, Generator

if sys.platform == "win32":
    def _loopback_socketpair_permitted() -> bool:
        """Return True if loopback TCP connections are permitted in this environment."""
        lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        csock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            lsock.bind(("127.0.0.1", 0))
            lsock.listen(1)
            csock.settimeout(0.2)
            csock.connect(lsock.getsockname())
            return True
        except OSError:
            return False
        finally:
            csock.close()
            lsock.close()

    if _loopback_socketpair_permitted():
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    else:
        import _overlapped

        class _DummyWakeupSocket:
            """No-op socket placeholder when loopback TCP self-pipes are blocked."""

            def fileno(self) -> int:
                return -1

            def close(self) -> None:
                pass

        class _SandboxSafeProactorEventLoop(asyncio.ProactorEventLoop):
            """ProactorEventLoop that uses IOCP wakeup instead of socket.socketpair()."""

            def _make_self_pipe(self) -> None:
                self._wakeup_ov = _overlapped.Overlapped(0)
                self._ssock = _DummyWakeupSocket()  # type: ignore[assignment]
                self._csock = _DummyWakeupSocket()  # type: ignore[assignment]
                self._internal_fds += 1

            def _close_self_pipe(self) -> None:
                super()._close_self_pipe()
                self._wakeup_ov = None

            def _loop_self_reading(self, f=None) -> None:
                return

            def _write_to_self(self) -> None:
                proactor = self._proactor
                ov = getattr(self, "_wakeup_ov", None)
                if proactor is not None and ov is not None:
                    _overlapped.PostQueuedCompletionStatus(
                        proactor._iocp, 0, 0, ov.address
                    )

        class _SandboxSafeProactorPolicy(asyncio.WindowsProactorEventLoopPolicy):
            """Event loop policy returning IOCP-wakeup ProactorEventLoop instances."""

            def new_event_loop(self) -> asyncio.AbstractEventLoop:
                return _SandboxSafeProactorEventLoop()

        asyncio.set_event_loop_policy(_SandboxSafeProactorPolicy())

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.core.security import hash_password
from app.db.base import Base
from app.db.session import get_db_session
from app.dependencies import get_current_active_user
from app.main import app
from app.models.user import User


@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
    except Exception:
        pass


@pytest.fixture
def anyio_backend() -> str:
    """Configure anyio backend to use asyncio."""
    return "asyncio"


@pytest.fixture(autouse=True)
def isolate_env_for_tests(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Generator[None, None, None]:
    """Isolate tests from developer .env keys and clear cached Settings."""
    if "test_config" not in request.node.nodeid:
        monkeypatch.setenv("OPENAI_API_KEY", "mock-key")
        monkeypatch.setenv("ALLOW_LEGACY_UNOWNED_ACCESS", "false")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture(autouse=True)
def mock_embeddings_in_integration_tests(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Automatically mock embedding generation for integration tests not targeting EmbeddingService directly."""
    if "test_embedding_service" in request.node.nodeid:
        return

    from app.services.embedding_service import EmbeddingService
    import hashlib
    import re
    import unicodedata
    import numpy as np

    async def mock_generate_embeddings(
        self: EmbeddingService, texts: list[str], *, model: str | None = None
    ) -> list[list[float]]:
        dim = self._settings.embedding_dimensions
        results: list[list[float]] = []
        for text in texts:
            folded = "".join(
                ch
                for ch in unicodedata.normalize("NFKD", text)
                if not unicodedata.combining(ch)
            )
            words = re.findall(r"\w+", folded.lower())
            arr = np.zeros(dim, dtype=float)
            for word in words:
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
                arr[h % dim] += 1.0
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            else:
                arr[0] = 1.0
            results.append(arr.tolist())
        return results

    async def mock_generate_embedding(
        self: EmbeddingService, text: str, *, model: str | None = None
    ) -> list[float]:
        return (await mock_generate_embeddings(self, [text], model=model))[0]

    monkeypatch.setattr(EmbeddingService, "generate_embeddings", mock_generate_embeddings)
    monkeypatch.setattr(EmbeddingService, "generate_embedding", mock_generate_embedding)


@pytest.fixture
async def db_engine() -> AsyncGenerator[AsyncEngine, None]:
    """Create an isolated in-memory SQLite engine for testing."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await engine.dispose()


@pytest.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """Provide an isolated database session per test."""
    session_factory = async_sessionmaker(
        bind=db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )
    async with session_factory() as session:
        yield session


_DEFAULT_TEST_USER_HASH = hash_password("TestPassword123!")


@pytest.fixture
async def test_user(db_session: AsyncSession) -> User:
    """Create and persist a default active user for authenticated integration tests."""
    user = User(
        email="testuser@example.com",
        hashed_password=_DEFAULT_TEST_USER_HASH,
        role="user",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    # Detach from db_session so subsequent rollbacks or expire_all() never expire loaded fields.
    db_session.expunge(user)
    return user


@pytest.fixture
async def raw_async_client(
    db_session: AsyncSession,
) -> AsyncGenerator[AsyncClient, None]:
    """Provide an unauthenticated AsyncClient wired only with the test database."""

    async def _override_get_db_session() -> AsyncGenerator[AsyncSession, None]:
        try:
            yield db_session
            await db_session.commit()
        except Exception:
            await db_session.rollback()
            raise

    app.dependency_overrides[get_db_session] = _override_get_db_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    app.dependency_overrides.pop(get_db_session, None)


@pytest.fixture
async def async_client(
    db_session: AsyncSession,
    test_user: User,
) -> AsyncGenerator[AsyncClient, None]:
    """Provide an authenticated AsyncClient wired with the test in-memory database."""

    async def _override_get_db_session() -> AsyncGenerator[AsyncSession, None]:
        try:
            yield db_session
            await db_session.commit()
        except Exception:
            await db_session.rollback()
            raise

    async def _override_get_current_active_user() -> User:
        return test_user

    app.dependency_overrides[get_db_session] = _override_get_db_session
    app.dependency_overrides[get_current_active_user] = _override_get_current_active_user

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    app.dependency_overrides.pop(get_current_active_user, None)
    app.dependency_overrides.pop(get_db_session, None)
