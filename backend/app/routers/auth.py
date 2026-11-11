"""Authentication REST API router for registration, login, and profile retrieval."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.dependencies import get_current_active_user
from app.models.user import User
from app.schemas.auth import TokenResponse, UserCreate, UserLogin, UserRead
from app.services import auth_service

router = APIRouter(
    prefix="/auth",
    tags=["auth"],
)


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: UserCreate,
    session: AsyncSession = Depends(get_db_session),
) -> UserRead:
    """Create a new user with hashed password and default 'user' role."""
    user = await auth_service.register_user(
        session,
        email=payload.email,
        password=payload.password,
    )
    return UserRead.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user and issue JWT token",
)
async def login(
    payload: UserLogin,
    session: AsyncSession = Depends(get_db_session),
) -> TokenResponse:
    """Validate email and password and return a Bearer JWT access token."""
    user = await auth_service.authenticate_user(
        session,
        email=payload.email,
        password=payload.password,
    )
    token = auth_service.create_user_token(user)
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user=UserRead.model_validate(user),
    )


@router.post(
    "/token",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="OAuth2 / JSON token endpoint",
)
async def token(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> TokenResponse:
    """Authenticate via JSON (`email`/`password`) or form-encoded (`username`/`password`)."""
    content_type = (request.headers.get("content-type") or "").lower()
    if (
        "application/x-www-form-urlencoded" in content_type
        or "multipart/form-data" in content_type
    ):
        form = await request.form()
        raw_email = str(form.get("username") or form.get("email") or "")
        raw_password = str(form.get("password") or "")
        try:
            credentials = UserLogin(email=raw_email, password=raw_password)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors(include_url=False),
            ) from exc
    else:
        try:
            body = await request.json()
            credentials = UserLogin.model_validate(body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors(include_url=False),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid JSON login payload.",
            ) from exc

    user = await auth_service.authenticate_user(
        session,
        email=credentials.email,
        password=credentials.password,
    )
    access_token = auth_service.create_user_token(user)
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserRead.model_validate(user),
    )


@router.get(
    "/me",
    response_model=UserRead,
    status_code=status.HTTP_200_OK,
    summary="Retrieve authenticated user profile",
)
async def get_me(
    current_user: User = Depends(get_current_active_user),
) -> UserRead:
    """Return the currently authenticated user's profile."""
    return UserRead.model_validate(current_user)
