"""Pydantic schemas for active infrastructure healthcheck diagnostics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DatabaseHealth(BaseModel):
    """Database connectivity and vector extension diagnostic details."""

    status: Literal["connected", "disconnected"] = Field(
        ...,
        description="Relational database connectivity status.",
    )
    dialect: str = Field(
        ...,
        description="Active SQLAlchemy SQL dialect (e.g., postgresql, sqlite).",
    )
    vector_extension: str = Field(
        ...,
        description="Vector search extension version or fallback engine status.",
    )
    error: str | None = Field(
        default=None,
        description="Sanitized diagnostic error summary when database checks fail.",
    )


class HealthResponse(BaseModel):
    """Structured response payload for GET /health diagnostics."""

    status: Literal["healthy", "unhealthy"] = Field(
        ...,
        description="Overall application health status.",
    )
    version: str = Field(
        ...,
        description="Backend application version.",
    )
    environment: str = Field(
        ...,
        description="Active runtime environment name.",
    )
    timestamp: str = Field(
        ...,
        description="UTC ISO-8601 timestamp when the diagnostic check completed.",
    )
    database: DatabaseHealth = Field(
        ...,
        description="Database connectivity and vector engine diagnostics.",
    )
    detail: str | None = Field(
        default=None,
        description="Sanitized diagnostic failure detail returned on HTTP 503.",
    )
