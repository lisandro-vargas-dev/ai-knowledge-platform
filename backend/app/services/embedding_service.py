"""Embedding service for generating vector representations of text.

Uses OpenAI-compatible client configuration to produce embeddings
for single texts and batches, with dimension validation and structured
error handling.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata
from typing import Any, Optional

import openai

from app.config import Settings, get_settings, is_mock_api_key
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
        self._mock_mode = client is None and is_mock_api_key(
            self._settings.openai_api_key
        )
        self._client: Optional[openai.AsyncOpenAI] = (
            None
            if self._mock_mode
            else (
                client
                or openai.AsyncOpenAI(
                    api_key=self._settings.openai_api_key or "sk-placeholder-not-a-real-key",
                    base_url=self._settings.openai_base_url,
                    timeout=self._settings.openai_timeout_seconds,
                    max_retries=self._settings.openai_max_retries,
                )
            )
        )

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        if self._client is not None:
            await self._client.close()

    @staticmethod
    def _build_mock_embedding(text: str, dimensions: int) -> list[float]:
        """Generate a deterministic normalized vector embedding for local mock mode."""
        folded = "".join(
            ch
            for ch in unicodedata.normalize("NFKD", text)
            if not unicodedata.combining(ch)
        )
        words = re.findall(r"\w+", folded.lower())
        vec = [0.0] * dimensions
        for word in words:
            digest = hashlib.md5(word.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % dimensions
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            return [v / norm for v in vec]
        vec[0] = 1.0
        return vec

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
            "Generating embeddings: model=%s, count=%d, expected_dimensions=%d, mock=%s",
            resolved_model,
            len(texts),
            expected_dim,
            self._mock_mode,
        )

        if self._mock_mode:
            return [
                self._build_mock_embedding(text, expected_dim)
                for text in texts
            ]

        assert self._client is not None
        batch_size = max(1, int(getattr(self._settings, "embedding_batch_size", 32)))
        embeddings: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            create_kwargs: dict[str, Any] = {
                "input": batch,
                "model": resolved_model,
            }
            if self._settings.embedding_send_dimensions:
                create_kwargs["dimensions"] = expected_dim

            try:
                response = await self._client.embeddings.create(**create_kwargs)
            except Exception as exc:
                raise map_openai_exception(exc, operation="embedding generation") from exc

            data_items = getattr(response, "data", None) or []

            def _resolve_item_index(pair: tuple[int, Any]) -> int:
                fallback_idx, item = pair
                idx = getattr(item, "index", None)
                return idx if isinstance(idx, int) else fallback_idx

            sorted_data = [
                item
                for _, item in sorted(
                    enumerate(data_items),
                    key=_resolve_item_index,
                )
            ]

            if getattr(response, "usage", None) is not None:
                usage = response.usage
                prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
                total_tokens = getattr(usage, "total_tokens", None) or 0
                logger.debug(
                    "Embedding usage (batch start=%d size=%d): prompt_tokens=%d, total_tokens=%d",
                    start,
                    len(batch),
                    prompt_tokens,
                    total_tokens,
                )

            batch_embeddings: list[list[float]] = []
            for item in sorted_data:
                raw_vec = getattr(item, "embedding", None)
                if raw_vec is None:
                    raise LLMError("Provider returned an empty or missing embedding vector.")
                vec = list(raw_vec)
                if len(vec) != expected_dim:
                    raise LLMError(
                        f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)}."
                    )
                batch_embeddings.append(vec)

            if len(batch_embeddings) != len(batch):
                raise LLMError(
                    f"Embedding count mismatch: expected {len(batch)} vectors for batch, "
                    f"got {len(batch_embeddings)}."
                )
            embeddings.extend(batch_embeddings)

        return embeddings
