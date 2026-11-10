"""Custom exception types for LLM integration errors.

These exceptions provide structured error information that the
API layer translates into appropriate HTTP responses.
"""

from __future__ import annotations

import logging

import openai

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base exception for LLM-related errors."""

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.detail = detail


class LLMAuthenticationError(LLMError):
    """Raised when the API key is missing or invalid."""


class LLMRateLimitError(LLMError):
    """Raised when the provider returns a rate-limit response."""


class LLMTimeoutError(LLMError):
    """Raised when a provider request times out."""


class LLMProviderError(LLMError):
    """Raised for unexpected provider-side errors (5xx, etc.)."""


class LLMInvalidRequestError(LLMError):
    """Raised when the provider rejects the request payload."""


def map_openai_exception(
    exc: Exception, *, operation: str = "provider request"
) -> LLMError:
    """Translate an OpenAI SDK or unexpected exception into a domain LLMError."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, openai.AuthenticationError):
        logger.error("Authentication failed during %s: %s", operation, exc)
        return LLMAuthenticationError(
            "Invalid or missing API key.",
            detail=str(exc),
        )
    if isinstance(exc, openai.RateLimitError):
        logger.warning("Rate limit hit during %s: %s", operation, exc)
        return LLMRateLimitError(
            "Rate limit exceeded. Try again later.",
            detail=str(exc),
        )
    if isinstance(exc, openai.APITimeoutError):
        logger.warning("Request timed out during %s: %s", operation, exc)
        return LLMTimeoutError(
            "Provider request timed out.",
            detail=str(exc),
        )
    if isinstance(exc, openai.BadRequestError):
        logger.error("Invalid request during %s: %s", operation, exc)
        return LLMInvalidRequestError(
            "The provider rejected the request.",
            detail=str(exc),
        )
    if isinstance(exc, openai.APIStatusError):
        logger.error(
            "Provider error during %s (status %s): %s",
            operation,
            exc.status_code,
            exc,
        )
        return LLMProviderError(
            f"Provider returned status {exc.status_code}.",
            detail=str(exc),
        )
    if isinstance(exc, openai.APIConnectionError):
        logger.error("Connection error during %s: %s", operation, exc)
        return LLMProviderError(
            "Could not connect to the provider.",
            detail=str(exc),
        )
    logger.error("Unexpected error during %s: %s", operation, exc)
    return LLMError(
        f"Unexpected error during {operation}: {exc}",
        detail=str(exc),
    )
