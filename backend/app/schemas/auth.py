"""Pydantic schemas for User authentication and JWT token responses."""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_email(value: str) -> str:
    """Validate and normalize email address format."""
    cleaned = value.strip().lower()
    if not cleaned or len(cleaned) > 255 or not _EMAIL_PATTERN.match(cleaned):
        raise ValueError("Invalid email address format.")
    return cleaned


class UserCreate(BaseModel):
    """Payload to register a new user account."""

    email: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="Unique email address for the user account.",
    )
    password: str = Field(
        ...,
        min_length=6,
        max_length=128,
        description="Account password (minimum 6 characters).",
    )

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        """Normalize and validate email format."""
        return _normalize_email(value)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        """Reject whitespace-only passwords."""
        if not value.strip():
            raise ValueError("Password must not be blank.")
        return value


class UserLogin(BaseModel):
    """Payload to authenticate an existing user."""

    email: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="Registered email address.",
    )
    password: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Plaintext account password.",
    )

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        """Normalize and validate email format."""
        return _normalize_email(value)


class UserRead(BaseModel):
    """Serialized public user representation (excludes hashed_password)."""

    id: uuid.UUID
    email: str
    role: Literal["admin", "user"] | str
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TokenResponse(BaseModel):
    """JWT authentication token response."""

    access_token: str
    token_type: str = "bearer"
    user: UserRead
