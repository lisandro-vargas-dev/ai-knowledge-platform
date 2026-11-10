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
from app.exceptions import LLMError, map_openai_exception

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Async service for generating vector embeddings via OpenAI-compatible API."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[openai.AsyncOpenAI] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client or openai.AsyncOpenAI(
            api_key=self._settings.openai_api_key or "sk-placeholder-not-a-real-key",
            base_url=self._settings.openai_base_url,
            timeout=self._settings.openai_timeout_seconds,
            max_retries=self._settings.openai_max_retries,
        )

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        await self._client.close()

    async def generate_embedding(
        self,
        text: str,
        *,
        model: Optional[str] = None,
    ) -> list[float]:
        """Generate an embedding vector for a single text string."""
        results = await self.generate_embeddings([text], model=model)
        if not results:
            raise LLMError("No embedding returned by the provider.")
        return results[0]

    async def generate_embeddings(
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
            response = await self._client.embeddings.create(
                input=texts,
                model=resolved_model,
            )
        except Exception as exc:
            raise map_openai_exception(exc, operation="embedding generation") from exc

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
