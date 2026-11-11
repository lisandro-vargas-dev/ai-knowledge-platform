"""Unit and integration tests for JWT security, password hashing, and /auth endpoints."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.security import (
    TokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.models.user import User

pytestmark = pytest.mark.anyio


class TestSecurityCrypto:
    """Unit tests for password hashing and HS256 JWT helpers."""

    def test_hash_and_verify_password_salted(self) -> None:
        h1 = hash_password("CorrectHorseBatteryStaple!")
        h2 = hash_password("CorrectHorseBatteryStaple!")
        assert h1 != h2
        assert "CorrectHorseBatteryStaple!" not in h1
        assert verify_password("CorrectHorseBatteryStaple!", h1) is True
        assert verify_password("CorrectHorseBatteryStaple!", h2) is True
        assert verify_password("WrongPassword", h1) is False
        assert verify_password("", h1) is False
        assert verify_password("anything", "malformed-hash") is False

    def test_create_and_decode_access_token_round_trip(self) -> None:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            jwt_secret_key="unit-test-secret-key-at-least-16-bytes",
            jwt_algorithm="HS256",
            jwt_access_token_expire_minutes=60,
        )
        token = create_access_token(
            {"sub": "user-123", "email": "alice@example.com", "role": "user"},
            settings=settings,
        )
        payload = decode_access_token(token, settings=settings)
        assert payload["sub"] == "user-123"
        assert payload["email"] == "alice@example.com"
        assert payload["role"] == "user"
        assert "exp" in payload
        assert "iat" in payload

    def test_decode_rejects_expired_tampered_and_alg_none_tokens(self) -> None:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            jwt_secret_key="unit-test-secret-key-at-least-16-bytes",
        )
        expired = create_access_token(
            {"sub": "user-123"},
            expires_delta=timedelta(seconds=-5),
            settings=settings,
        )
        with pytest.raises(TokenError, match="expired"):
            decode_access_token(expired, settings=settings)

        valid = create_access_token({"sub": "user-123"}, settings=settings)
        header, payload, sig = valid.split(".")
        tampered_sig = f"{header}.{payload}.{'A' * len(sig)}"
        with pytest.raises(TokenError, match="signature"):
            decode_access_token(tampered_sig, settings=settings)

        none_header = (
            base64.urlsafe_b64encode(
                json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8")
            )
            .rstrip(b"=")
            .decode("ascii")
        )
        with pytest.raises(TokenError, match="algorithm"):
            decode_access_token(f"{none_header}.{payload}.", settings=settings)

        with pytest.raises(TokenError):
            decode_access_token("not-a-jwt", settings=settings)


class TestAuthEndpoints:
    """Integration tests for /auth/register, /auth/login, /auth/token, and /auth/me."""

    async def test_register_success_and_duplicate_email_409(
        self, raw_async_client: AsyncClient
    ) -> None:
        res = await raw_async_client.post(
            "/auth/register",
            json={"email": "Alice@Example.com", "password": "StrongPassword123"},
        )
        assert res.status_code == 201
        data = res.json()
        assert uuid.UUID(data["id"])
        assert data["email"] == "alice@example.com"
        assert data["role"] == "user"
        assert data["is_active"] is True
        assert "created_at" in data
        assert "hashed_password" not in data

        # Duplicate email (even with different casing) returns 409 Conflict
        dup = await raw_async_client.post(
            "/auth/register",
            json={"email": "alice@example.com", "password": "AnotherPassword456"},
        )
        assert dup.status_code == 409
        assert "already exists" in dup.json()["detail"].lower()

    async def test_register_validation_errors_return_422(
        self, raw_async_client: AsyncClient
    ) -> None:
        bad_email = await raw_async_client.post(
            "/auth/register",
            json={"email": "not-an-email", "password": "StrongPassword123"},
        )
        assert bad_email.status_code == 422

        short_pw = await raw_async_client.post(
            "/auth/register",
            json={"email": "bob@example.com", "password": "123"},
        )
        assert short_pw.status_code == 422

    async def test_login_and_me_success_and_invalid_credentials(
        self, raw_async_client: AsyncClient
    ) -> None:
        await raw_async_client.post(
            "/auth/register",
            json={"email": "bob@example.com", "password": "SecretPassword!1"},
        )

        # Bad password -> 401
        bad_pw = await raw_async_client.post(
            "/auth/login",
            json={"email": "bob@example.com", "password": "WrongPassword"},
        )
        assert bad_pw.status_code == 401
        assert bad_pw.headers.get("www-authenticate") == "Bearer"

        # Unknown user -> 401
        unknown = await raw_async_client.post(
            "/auth/login",
            json={"email": "nobody@example.com", "password": "SecretPassword!1"},
        )
        assert unknown.status_code == 401
        assert unknown.headers.get("www-authenticate") == "Bearer"

        # Valid login -> 200 with bearer JWT and user profile
        login_res = await raw_async_client.post(
            "/auth/login",
            json={"email": "bob@example.com", "password": "SecretPassword!1"},
        )
        assert login_res.status_code == 200
        body = login_res.json()
        assert body["token_type"] == "bearer"
        assert body["user"]["email"] == "bob@example.com"
        token = body["access_token"]
        assert len(token.split(".")) == 3

        # GET /auth/me with Bearer token -> 200
        me_res = await raw_async_client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_res.status_code == 200
        assert me_res.json()["email"] == "bob@example.com"

        # POST /auth/token works with OAuth2 form-encoded payload too
        oauth_res = await raw_async_client.post(
            "/auth/token",
            data={"username": "bob@example.com", "password": "SecretPassword!1"},
        )
        assert oauth_res.status_code == 200
        assert oauth_res.json()["token_type"] == "bearer"
        assert oauth_res.json()["user"]["email"] == "bob@example.com"

    async def test_protected_endpoints_reject_missing_invalid_and_inactive_tokens(
        self, raw_async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        # Missing Authorization header -> 401 with WWW-Authenticate: Bearer
        for method, path in [
            ("GET", "/auth/me"),
            ("GET", "/workspaces"),
            ("GET", "/conversations"),
            ("POST", "/chat/completions"),
        ]:
            res = await raw_async_client.request(method, path)
            assert res.status_code == 401
            assert res.headers.get("www-authenticate") == "Bearer"

        # Invalid bearer token -> 401
        bad_token_res = await raw_async_client.get(
            "/auth/me",
            headers={"Authorization": "Bearer invalid.jwt.token"},
        )
        assert bad_token_res.status_code == 401
        assert bad_token_res.headers.get("www-authenticate") == "Bearer"

        # Inactive user cannot log in or use existing token -> 403
        inactive = User(
            email="disabled@example.com",
            hashed_password=hash_password("ValidPass123!"),
            role="user",
            is_active=False,
        )
        db_session.add(inactive)
        await db_session.commit()
        await db_session.refresh(inactive)
        inactive_id = str(inactive.id)

        login_inactive = await raw_async_client.post(
            "/auth/login",
            json={"email": "disabled@example.com", "password": "ValidPass123!"},
        )
        assert login_inactive.status_code == 403

        forged_for_inactive = create_access_token({"sub": inactive_id})
        me_inactive = await raw_async_client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {forged_for_inactive}"},
        )
        assert me_inactive.status_code == 403

    async def test_all_protected_routes_return_401_with_bearer_challenge(
        self, raw_async_client: AsyncClient
    ) -> None:
        random_ws = uuid.uuid4()
        random_doc = uuid.uuid4()
        random_conv = uuid.uuid4()
        protected_calls: list[tuple[str, str]] = [
            ("GET", "/auth/me"),
            ("POST", "/chat/completions"),
            ("POST", "/workspaces"),
            ("GET", "/workspaces"),
            ("GET", f"/workspaces/{random_ws}"),
            ("PATCH", f"/workspaces/{random_ws}"),
            ("DELETE", f"/workspaces/{random_ws}"),
            ("POST", f"/workspaces/{random_ws}/documents/upload"),
            ("GET", f"/workspaces/{random_ws}/documents"),
            ("GET", f"/workspaces/{random_ws}/documents/{random_doc}"),
            ("GET", f"/workspaces/{random_ws}/documents/{random_doc}/chunks"),
            ("DELETE", f"/workspaces/{random_ws}/documents/{random_doc}"),
            ("GET", f"/documents/{random_doc}/chunks"),
            ("POST", f"/workspaces/{random_ws}/search"),
            ("POST", f"/workspaces/{random_ws}/rag"),
            ("POST", f"/workspaces/{random_ws}/rag/stream"),
            ("POST", "/conversations"),
            ("GET", "/conversations"),
            ("GET", f"/conversations/{random_conv}"),
            ("PATCH", f"/conversations/{random_conv}"),
            ("DELETE", f"/conversations/{random_conv}"),
            ("GET", f"/conversations/{random_conv}/messages"),
        ]

        for method, path in protected_calls:
            res = await raw_async_client.request(method, path)
            assert res.status_code == 401, f"{method} {path} returned {res.status_code}"
            assert res.headers.get("www-authenticate") == "Bearer"

            basic_res = await raw_async_client.request(
                method,
                path,
                headers={"Authorization": "Basic dXNlcjpwYXNz"},
            )
            assert basic_res.status_code == 401
            assert basic_res.headers.get("www-authenticate") == "Bearer"
