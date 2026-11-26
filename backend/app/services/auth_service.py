"""Authentication service layer for registration and credential verification."""

from __future__ import annotations

import asyncio

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from app.models.user import User

# Dummy password hash used to keep failed-login verification timing balanced
_DUMMY_HASH = hash_password("timing-padding-placeholder-secret")


async def get_user_by_email(session: AsyncSession, email: str) -> User | None:
    """Return user matching normalized email address, or None."""
    normalized = email.strip().lower()
    stmt = select(User).where(User.email == normalized)
    return (await session.execute(stmt)).scalar_one_or_none()


async def register_user(
    session: AsyncSession,
    *,
    email: str,
    password: str,
) -> User:
    """Register a new standard user account, rejecting duplicates with HTTP 409."""
    normalized_email = email.strip().lower()
    existing = await get_user_by_email(session, normalized_email)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists.",
        )

    hashed_pw = await asyncio.to_thread(hash_password, password)
    user = User(
        email=normalized_email,
        hashed_password=hashed_pw,
        role="user",
        is_active=True,
    )
    session.add(user)
    try:
        async with session.begin_nested():
            await session.flush()
    except IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists.",
        ) from exc
    await session.refresh(user)
    return user


async def authenticate_user(
    session: AsyncSession,
    *,
    email: str,
    password: str,
) -> User:
    """Verify user credentials and active status, raising 401/403 on failure."""
    normalized_email = email.strip().lower()
    user = await get_user_by_email(session, normalized_email)
    if user is None:
        await asyncio.to_thread(verify_password, password, _DUMMY_HASH)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    is_valid = await asyncio.to_thread(verify_password, password, user.hashed_password)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    return user


def create_user_token(user: User) -> str:
    """Issue a signed JWT access token for an authenticated user."""
    return create_access_token(
        data={
            "sub": str(user.id),
            "email": user.email,
            "role": user.role,
        }
    )
