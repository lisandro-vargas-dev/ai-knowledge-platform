"""Unit tests for EmbeddingService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from app.config import SCHEMA_EMBEDDING_DIMENSIONS, Settings
from app.exceptions import (
    LLMAuthenticationError,
    LLMError,
    LLMInvalidRequestError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.services.embedding_service import EmbeddingService

pytestmark = pytest.mark.anyio


def _make_mock_item(index: int, vector: list[float]) -> MagicMock:
    item = MagicMock()
    item.index = index
    item.embedding = vector
    return item


def _make_vector(seed: float) -> list[float]:
    return [seed] + [0.0] * (SCHEMA_EMBEDDING_DIMENSIONS - 1)


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedding_model="text-embedding-3-small",
        embedding_dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
        openai_api_key="sk-test-key",
    )


class TestEmbeddingService:
    """Tests for single and batch embedding generation, dimension validation, and errors."""

    async def test_generate_embedding_success(self) -> None:
        settings = _test_settings()
        expected_vec = _make_vector(0.1)
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [_make_mock_item(0, expected_vec)]
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(settings=settings, client=mock_client)
        vector = await service.generate_embedding("Hello world")

        assert vector == expected_vec
        mock_client.embeddings.create.assert_awaited_once_with(
            input=["Hello world"],
            model="text-embedding-3-small",
            dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
        )

    async def test_generate_embeddings_batch_preserves_order(self) -> None:
        settings = _test_settings()
        vec_0 = _make_vector(0.1)
        vec_1 = _make_vector(0.5)
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Return out-of-order to test index sorting
        mock_response.data = [
            _make_mock_item(1, vec_1),
            _make_mock_item(0, vec_0),
        ]
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(settings=settings, client=mock_client)
        results = await service.generate_embeddings(["First text", "Second text"])

        assert len(results) == 2
        assert results[0] == vec_0
        assert results[1] == vec_1
        mock_client.embeddings.create.assert_awaited_once_with(
            input=["First text", "Second text"],
            model="text-embedding-3-small",
            dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
        )

    async def test_generate_embeddings_empty_list_returns_empty(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock()
        service = EmbeddingService(settings=settings, client=mock_client)

        results = await service.generate_embeddings([])
        assert results == []
        mock_client.embeddings.create.assert_not_called()

    async def test_generate_embeddings_omits_dimensions_when_disabled(self) -> None:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            embedding_model="text-embedding-3-small",
            embedding_dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
            embedding_send_dimensions=False,
            openai_api_key="sk-test-key",
        )
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [_make_mock_item(0, _make_vector(0.1))]
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(settings=settings, client=mock_client)
        await service.generate_embedding("Hello world")

        mock_client.embeddings.create.assert_awaited_once_with(
            input=["Hello world"],
            model="text-embedding-3-small",
        )

    async def test_dimension_mismatch_raises_llm_error(self) -> None:
        settings = _test_settings()  # expects dimension = 1536
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Returns 2 dimensions instead of 1536
        mock_response.data = [_make_mock_item(0, [0.1, 0.2])]
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMError) as exc_info:
            await service.generate_embedding("Test text")

        assert "dimension mismatch" in str(exc_info.value).lower()

    async def test_timeout_raises_llm_timeout_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=openai.APITimeoutError(
                request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
            )
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMTimeoutError):
            await service.generate_embedding("Test timeout")

    async def test_auth_error_raises_llm_auth_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=openai.AuthenticationError(
                "Invalid key",
                response=httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com")),
                body=None,
            )
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMAuthenticationError):
            await service.generate_embedding("Test auth")

    async def test_rate_limit_raises_llm_rate_limit_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=openai.RateLimitError(
                "Rate limit",
                response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com")),
                body=None,
            )
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMRateLimitError):
            await service.generate_embedding("Test rate limit")

    async def test_bad_request_raises_llm_invalid_request_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=openai.BadRequestError(
                "Invalid input",
                response=httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com")),
                body=None,
            )
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMInvalidRequestError):
            await service.generate_embedding("Test bad request")

    async def test_connection_error_raises_llm_provider_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=openai.APIConnectionError(
                request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
            )
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMProviderError):
            await service.generate_embedding("Test connection error")

    async def test_unexpected_error_raises_llm_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=RuntimeError("unexpected embedding failure")
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMError, match="unexpected embedding failure"):
            await service.generate_embedding("Test unexpected error")

    async def test_close_closes_async_client(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.close = AsyncMock()

        service = EmbeddingService(settings=settings, client=mock_client)
        await service.close()

        mock_client.close.assert_awaited_once()

    async def test_mock_mode_generates_deterministic_normalized_vectors(self) -> None:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            embedding_model="text-embedding-3-small",
            embedding_dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
            openai_api_key="mock-key",
        )
        service = EmbeddingService(settings=settings)
        assert service._mock_mode is True
        assert service._client is None

        vectors = await service.generate_embeddings(
            ["Helios reactor temperature", "Helios reactor temperature", "Unrelated ocean coral"]
        )
        assert len(vectors) == 3
        assert len(vectors[0]) == SCHEMA_EMBEDDING_DIMENSIONS
        assert vectors[0] == vectors[1]
        assert vectors[0] != vectors[2]
        await service.close()

    async def test_generate_embeddings_handles_none_index_and_none_usage(self) -> None:
        """Verify provider responses with item.index=None and usage=None do not raise TypeError."""
        settings = _test_settings()
        vec_0 = _make_vector(0.1)
        vec_1 = _make_vector(0.2)

        item_0 = MagicMock()
        item_0.index = None
        item_0.embedding = vec_0

        item_1 = MagicMock()
        item_1.index = None
        item_1.embedding = vec_1

        mock_response = MagicMock()
        mock_response.data = [item_0, item_1]
        mock_response.usage = None

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(settings=settings, client=mock_client)
        results = await service.generate_embeddings(["Chunk 1", "Chunk 2"])

        assert len(results) == 2
        assert results[0] == vec_0
        assert results[1] == vec_1

    async def test_generate_embeddings_handles_mixed_none_and_int_indices_and_none_usage_tokens(
        self,
    ) -> None:
        """Verify provider responses with mixed indices and None usage metrics succeed."""
        settings = _test_settings()
        vec_0 = _make_vector(0.3)
        vec_1 = _make_vector(0.4)

        item_0 = MagicMock()
        item_0.index = 1
        item_0.embedding = vec_0

        item_1 = MagicMock()
        item_1.index = None
        item_1.embedding = vec_1

        mock_response = MagicMock()
        mock_response.data = [item_0, item_1]
        mock_response.usage = MagicMock(prompt_tokens=None, total_tokens=None)

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(settings=settings, client=mock_client)
        results = await service.generate_embeddings(["Chunk A", "Chunk B"])

        assert len(results) == 2
        # When item_0 has index 1 and item_1 has fallback index 1:
        # Both are converted and processed without any TypeError.

    async def test_generate_embeddings_splits_into_configured_sub_batches_and_validates_count(
        self,
    ) -> None:
        """Large input lists split cleanly across embedding_batch_size and detect count mismatch."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            embedding_model="text-embedding-3-small",
            embedding_dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
            embedding_batch_size=2,
            openai_api_key="sk-test-key",
        )
        batch1_resp = MagicMock()
        batch1_resp.data = [_make_mock_item(0, _make_vector(0.1)), _make_mock_item(1, _make_vector(0.2))]
        batch1_resp.usage = None

        batch2_resp = MagicMock()
        batch2_resp.data = [_make_mock_item(0, _make_vector(0.3))]
        batch2_resp.usage = None

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(side_effect=[batch1_resp, batch2_resp])

        service = EmbeddingService(settings=settings, client=mock_client)
        results = await service.generate_embeddings(["Text A", "Text B", "Text C"])

        assert len(results) == 3
        assert results[0] == _make_vector(0.1)
        assert results[1] == _make_vector(0.2)
        assert results[2] == _make_vector(0.3)
        assert mock_client.embeddings.create.await_count == 2

        # Mismatched count in response raises LLMError
        bad_resp = MagicMock()
        bad_resp.data = [_make_mock_item(0, _make_vector(0.1))]
        bad_resp.usage = None
        mock_client.embeddings.create = AsyncMock(return_value=bad_resp)
        with pytest.raises(LLMError, match="Embedding count mismatch"):
            await service.generate_embeddings(["Text A", "Text B"])

    async def test_mock_embedding_folds_spanish_accents(self) -> None:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            embedding_dimensions=SCHEMA_EMBEDDING_DIMENSIONS,
            openai_api_key="mock-key",
        )
        service = EmbeddingService(settings=settings)
        vec_accented = await service.generate_embedding("Jorge López Fábrica")
        vec_plain = await service.generate_embedding("Jorge Lopez Fabrica")
        assert vec_accented == vec_plain
