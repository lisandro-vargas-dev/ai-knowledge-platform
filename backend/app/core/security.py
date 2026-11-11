"""Cryptographic helpers for password hashing and HS256 JWT tokens.

Uses Python standard-library primitives (scrypt / PBKDF2-HMAC-SHA256 and
HMAC-SHA256 JWT) so authentication has zero native wheel or version friction.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import Settings, get_settings

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 32 * 1024 * 1024
_PBKDF2_ITERATIONS = 120_000
_SALT_BYTES = 16
_ALLOWED_JWT_ALGORITHMS = frozenset({"HS256"})


class TokenError(Exception):
    """Raised when a JWT access token is malformed, invalid, or expired."""


def _b64url_encode(data: bytes) -> str:
    """Encode bytes into unpadded URL-safe Base64 ASCII."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    """Decode unpadded URL-safe Base64 ASCII into bytes."""
    if not isinstance(segment, str) or not segment:
        raise TokenError("Token segment must be a non-empty string.")
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(f"{segment}{padding}".encode("ascii"))
    except (binascii.Error, ValueError, UnicodeEncodeError) as exc:
        raise TokenError("Malformed Base64URL token segment.") from exc


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted scrypt (with PBKDF2 fallback)."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")

    salt = secrets.token_bytes(_SALT_BYTES)
    salt_b64 = _b64url_encode(salt)

    if hasattr(hashlib, "scrypt"):
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            maxmem=_SCRYPT_MAXMEM,
            dklen=_SCRYPT_DKLEN,
        )
        return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${_b64url_encode(dk)}"

    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_b64}${_b64url_encode(dk)}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored scrypt or PBKDF2 hash."""
    if (
        not isinstance(plain_password, str)
        or not isinstance(hashed_password, str)
        or not plain_password
        or not hashed_password
    ):
        return False

    parts = hashed_password.split("$")
    try:
        scheme = parts[0]
        if scheme == "scrypt" and len(parts) == 6 and hasattr(hashlib, "scrypt"):
            n = int(parts[1])
            r = int(parts[2])
            p = int(parts[3])
            salt = _b64url_decode(parts[4])
            expected = _b64url_decode(parts[5])
            if n <= 1 or r <= 0 or p <= 0 or not expected:
                return False
            computed = hashlib.scrypt(
                plain_password.encode("utf-8"),
                salt=salt,
                n=n,
                r=r,
                p=p,
                maxmem=max(_SCRYPT_MAXMEM, 256 * n * r),
                dklen=len(expected),
            )
            return hmac.compare_digest(computed, expected)

        if scheme == "pbkdf2_sha256" and len(parts) == 4:
            iterations = int(parts[1])
            salt = _b64url_decode(parts[2])
            expected = _b64url_decode(parts[3])
            if iterations <= 0 or not expected:
                return False
            computed = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt,
                iterations,
                dklen=len(expected),
            )
            return hmac.compare_digest(computed, expected)
    except (ValueError, TokenError):
        return False

    return False


def create_access_token(
    data: dict[str, Any],
    expires_delta: timedelta | None = None,
    *,
    settings: Settings | None = None,
) -> str:
    """Create a signed HS256 JWT access token with expiration claim."""
    cfg = settings or get_settings()
    if cfg.jwt_algorithm not in _ALLOWED_JWT_ALGORITHMS:
        raise ValueError(f"Unsupported JWT algorithm: {cfg.jwt_algorithm}")

    now = datetime.now(timezone.utc)
    delta = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=cfg.jwt_access_token_expire_minutes)
    )
    expire = now + delta

    payload: dict[str, Any] = dict(data)
    payload["iat"] = int(now.timestamp())
    payload["exp"] = int(expire.timestamp())

    header = {"alg": cfg.jwt_algorithm, "typ": "JWT"}
    header_b64 = _b64url_encode(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}"
    signature = hmac.new(
        cfg.jwt_secret_key.encode("utf-8"),
        signing_input.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{signing_input}.{_b64url_encode(signature)}"


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate signature, algorithm, and expiration of a JWT and return claims."""
    if not isinstance(token, str) or not token:
        raise TokenError("Missing access token.")

    segments = token.split(".")
    if len(segments) != 3:
        raise TokenError("Invalid JWT structure.")

    header_b64, payload_b64, sig_b64 = segments
    cfg = settings or get_settings()
    if cfg.jwt_algorithm not in _ALLOWED_JWT_ALGORITHMS:
        raise TokenError("Unsupported configured JWT algorithm.")

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TokenError("Invalid JWT header.") from exc

    if not isinstance(header, dict) or header.get("alg") != cfg.jwt_algorithm:
        raise TokenError("JWT algorithm mismatch.")

    signing_input = f"{header_b64}.{payload_b64}"
    expected_sig = hmac.new(
        cfg.jwt_secret_key.encode("utf-8"),
        signing_input.encode("ascii"),
        hashlib.sha256,
    ).digest()
    actual_sig = _b64url_decode(sig_b64)

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise TokenError("Invalid token signature.")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TokenError("Invalid JWT payload.") from exc

    if not isinstance(payload, dict):
        raise TokenError("JWT payload must be a JSON object.")

    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise TokenError("Token missing valid 'exp' claim.")

    now_ts = datetime.now(timezone.utc).timestamp()
    if float(exp) <= now_ts:
        raise TokenError("Token has expired.")

    nbf = payload.get("nbf")
    if nbf is not None:
        if isinstance(nbf, bool) or not isinstance(nbf, (int, float)):
            raise TokenError("Token has invalid 'nbf' claim.")
        if float(nbf) > now_ts:
            raise TokenError("Token is not yet valid.")

    return payload
