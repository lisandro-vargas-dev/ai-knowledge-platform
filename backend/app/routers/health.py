"""Active infrastructure healthcheck and database diagnostic router."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db_session
from app.schemas.health import DatabaseHealth, HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

HEALTHCHECK_TIMEOUT_SECONDS = 3.0

_CREDENTIAL_URL_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+)@")
_KEY_VALUE_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api_key)\s*=\s*([^\s,;'\"]+)"
)


def _utc_timestamp_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_dialect(session: AsyncSession) -> str:
    """Detect active SQL dialect from the session bind or settings fallback."""
    try:
        bind = session.get_bind()
        if bind is not None:
            dialect = getattr(bind, "dialect", None)
            name = getattr(dialect, "name", None)
            if isinstance(name, str) and name:
                return name
    except Exception:
        pass

    db_url = get_settings().database_url.lower()
    if db_url.startswith("postgresql"):
        return "postgresql"
    if db_url.startswith("sqlite"):
        return "sqlite"
    return "unknown"


def _sanitize_error_message(exc: Exception) -> str:
    """Sanitize database exception messages so credentials are never leaked."""
    exc_type = type(exc).__name__
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return f"Database connectivity check timed out ({exc_type})."

    raw = str(exc).splitlines()[0].strip() if str(exc) else ""
    if not raw:
        return f"Database connectivity check failed ({exc_type})."

    sanitized = _CREDENTIAL_URL_RE.sub(r"\1***:***@", raw)
    sanitized = _KEY_VALUE_SECRET_RE.sub(r"\1=***", sanitized)
    sanitized = sanitized.split("(Background on this error")[0].strip()
    if len(sanitized) > 200:
        sanitized = sanitized[:197] + "..."
    return (
        f"{exc_type}: {sanitized}"
        if sanitized
        else f"Database connectivity check failed ({exc_type})."
    )


async def _run_database_diagnostics(
    session: AsyncSession,
    dialect: str,
) -> str:
    """Execute a fast connectivity check and inspect vector extension support."""
    await session.execute(text("SELECT 1"))

    if dialect == "postgresql":
        result = await session.execute(
            text("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
        )
        row = result.first()
        if row is not None and len(row) >= 2 and row[1]:
            return f"pgvector_{row[1]}"
        return "not_installed"

    if dialect == "sqlite":
        return "sqlite_fallback"

    return "unsupported"


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    responses={
        200: {
            "model": HealthResponse,
            "description": "Service and database infrastructure are healthy",
        },
        503: {
            "model": HealthResponse,
            "description": "Database connectivity or diagnostic check failed",
        },
    },
    summary="Perform real-time database and vector engine health diagnostics",
)
async def get_health(
    session: AsyncSession = Depends(get_db_session),
) -> HealthResponse | JSONResponse:
    """Verify database connectivity and vector extension availability."""
    settings = get_settings()
    dialect = _detect_dialect(session)
    timestamp = _utc_timestamp_iso()

    try:
        vector_extension = await asyncio.wait_for(
            _run_database_diagnostics(session, dialect),
            timeout=HEALTHCHECK_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        sanitized_error = _sanitize_error_message(exc)
        logger.warning("Healthcheck database diagnostic failed: %s", sanitized_error)
        try:
            if session.in_transaction():
                await session.rollback()
        except Exception:
            pass

        unhealthy_payload = HealthResponse(
            status="unhealthy",
            version=settings.app_version,
            environment=settings.environment,
            timestamp=timestamp,
            database=DatabaseHealth(
                status="disconnected",
                dialect=dialect,
                vector_extension="unavailable",
                error=sanitized_error,
            ),
            detail=sanitized_error,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=unhealthy_payload.model_dump(exclude_none=True),
        )

    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        environment=settings.environment,
        timestamp=timestamp,
        database=DatabaseHealth(
            status="connected",
            dialect=dialect,
            vector_extension=vector_extension,
        ),
    )
