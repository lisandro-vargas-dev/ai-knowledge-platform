"""Embedding service for generating vector representations of text.

Uses OpenAI-compatible client configuration to produce embeddings
for single texts and batches, with dimension validation and structured
error handling.
"""

from __future__ import annotations

import logging
from typing import Optional

import openai

from app.config import Settings, get_settings
from app.exceptions import (
    LLMAuthenticationError,
    LLMError,
    LLMInvalidRequestError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating vector embeddings via OpenAI-compatible API."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[openai.OpenAI] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client or openai.OpenAI(
            api_key=self._settings.openai_api_key or "sk-placeholder-not-a-real-key",
            base_url=self._settings.openai_base_url,
            timeout=self._settings.openai_timeout_seconds,
            max_retries=self._settings.openai_max_retries,
        )

    def generate_embedding(
        self,
        text: str,
        *,
        model: Optional[str] = None,
    ) -> list[float]:
        """Generate an embedding vector for a single text string."""
        results = self.generate_embeddings([text], model=model)
        if not results:
            raise LLMError("No embedding returned by the provider.")
        return results[0]

    def generate_embeddings(
        self,
        texts: list[str],
        *,
        model: Optional[str] = None,
    ) -> list[list[float]]:
        """Generate embedding vectors for a batch of text strings."""
        if not texts:
            return []

        resolved_model = model or self._settings.embedding_model
        expected_dim = self._settings.embedding_dimensions

        logger.info(
            "Generating embeddings: model=%s, count=%d, expected_dimensions=%d",
            resolved_model,
            len(texts),
            expected_dim,
        )

        try:
            response = self._client.embeddings.create(
                input=texts,
                model=resolved_model,
            )
        except openai.AuthenticationError as exc:
            logger.error("Authentication failed during embedding generation: %s", exc)
            raise LLMAuthenticationError(
                "Invalid or missing API key.",
                detail=str(exc),
            ) from exc
        except openai.RateLimitError as exc:
            logger.warning("Rate limit hit during embedding generation: %s", exc)
            raise LLMRateLimitError(
                "Rate limit exceeded. Try again later.",
                detail=str(exc),
            ) from exc
        except openai.APITimeoutError as exc:
            logger.warning("Timeout during embedding generation: %s", exc)
            raise LLMTimeoutError(
                "Embedding provider request timed out.",
                detail=str(exc),
            ) from exc
        except openai.BadRequestError as exc:
            logger.error("Invalid request during embedding generation: %s", exc)
            raise LLMInvalidRequestError(
                "The provider rejected the embedding request.",
                detail=str(exc),
            ) from exc
        except openai.APIStatusError as exc:
            logger.error(
                "Provider error during embedding generation (status %s): %s",
                exc.status_code,
                exc,
            )
            raise LLMProviderError(
                f"Provider returned status {exc.status_code}.",
                detail=str(exc),
            ) from exc
        except openai.APIConnectionError as exc:
            logger.error("Connection error during embedding generation: %s", exc)
            raise LLMProviderError(
                "Could not connect to the embedding provider.",
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.error("Unexpected error during embedding generation: %s", exc)
            raise LLMError(
                f"Unexpected error generating embeddings: {exc}",
                detail=str(exc),
            ) from exc

        # Sort items by index to guarantee input ordering
        sorted_data = sorted(response.data, key=lambda item: item.index)
        embeddings: list[list[float]] = []

        for item in sorted_data:
            vec = list(item.embedding)
            if len(vec) != expected_dim:
                raise LLMError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)}."
                )
            embeddings.append(vec)

        return embeddings
