"""Unit tests for EmbeddingService."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from app.config import Settings
from app.exceptions import (
    LLMAuthenticationError,
    LLMError,
    LLMInvalidRequestError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.services.embedding_service import EmbeddingService


def _make_mock_item(index: int, vector: list[float]) -> MagicMock:
    item = MagicMock()
    item.index = index
    item.embedding = vector
    return item


def _test_settings() -> Settings:
    return Settings(
        embedding_model="text-embedding-3-small",
        embedding_dimensions=4,
        openai_api_key="sk-test-key",
    )


class TestEmbeddingService:
    """Tests for single and batch embedding generation, dimension validation, and errors."""

    def test_generate_embedding_success(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [_make_mock_item(0, [0.1, 0.2, 0.3, 0.4])]
        mock_client.embeddings.create.return_value = mock_response

        service = EmbeddingService(settings=settings, client=mock_client)
        vector = service.generate_embedding("Hello world")

        assert vector == [0.1, 0.2, 0.3, 0.4]
        mock_client.embeddings.create.assert_called_once_with(
            input=["Hello world"],
            model="text-embedding-3-small",
        )

    def test_generate_embeddings_batch_preserves_order(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Return out-of-order to test index sorting
        mock_response.data = [
            _make_mock_item(1, [0.5, 0.6, 0.7, 0.8]),
            _make_mock_item(0, [0.1, 0.2, 0.3, 0.4]),
        ]
        mock_client.embeddings.create.return_value = mock_response

        service = EmbeddingService(settings=settings, client=mock_client)
        results = service.generate_embeddings(["First text", "Second text"])

        assert len(results) == 2
        assert results[0] == [0.1, 0.2, 0.3, 0.4]
        assert results[1] == [0.5, 0.6, 0.7, 0.8]
        mock_client.embeddings.create.assert_called_once_with(
            input=["First text", "Second text"],
            model="text-embedding-3-small",
        )

    def test_generate_embeddings_empty_list_returns_empty(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        service = EmbeddingService(settings=settings, client=mock_client)

        results = service.generate_embeddings([])
        assert results == []
        mock_client.embeddings.create.assert_not_called()

    def test_dimension_mismatch_raises_llm_error(self) -> None:
        settings = _test_settings()  # expects dimension = 4
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Returns 2 dimensions instead of 4
        mock_response.data = [_make_mock_item(0, [0.1, 0.2])]
        mock_client.embeddings.create.return_value = mock_response

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMError) as exc_info:
            service.generate_embedding("Test text")

        assert "dimension mismatch" in str(exc_info.value).lower()

    def test_timeout_raises_llm_timeout_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = openai.APITimeoutError(
            request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMTimeoutError):
            service.generate_embedding("Test timeout")

    def test_auth_error_raises_llm_auth_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = openai.AuthenticationError(
            "Invalid key",
            response=httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com")),
            body=None,
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMAuthenticationError):
            service.generate_embedding("Test auth")

    def test_rate_limit_raises_llm_rate_limit_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = openai.RateLimitError(
            "Rate limit",
            response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com")),
            body=None,
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMRateLimitError):
            service.generate_embedding("Test rate limit")

    def test_bad_request_raises_llm_invalid_request_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = openai.BadRequestError(
            "Invalid input",
            response=httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com")),
            body=None,
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMInvalidRequestError):
            service.generate_embedding("Test bad request")

    def test_connection_error_raises_llm_provider_error(self) -> None:
        settings = _test_settings()
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = openai.APIConnectionError(
            request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
        )

        service = EmbeddingService(settings=settings, client=mock_client)
        with pytest.raises(LLMProviderError):
            service.generate_embedding("Test connection error")
