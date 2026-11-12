"""Unit tests for app.llm_client — OpenAI client wrapper.

All tests use mocks — no real API calls are made.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice as ChunkChoice,
    ChoiceDelta,
)
from openai.types.completion_usage import CompletionUsage

from app.config import Settings
from app.exceptions import (
    LLMAuthenticationError,
    LLMError,
    LLMInvalidRequestError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm_client import OpenAIClient

pytestmark = pytest.mark.anyio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_settings(**overrides) -> Settings:
    """Create a Settings instance with test defaults (no .env file)."""
    defaults = {
        "openai_api_key": "sk-test-key",
        "openai_model": "gpt-4o-mini",
        "openai_base_url": "https://api.openai.com/v1",
        "openai_timeout_seconds": 10.0,
        "openai_max_retries": 0,
        "openai_max_tokens": 256,
        "openai_temperature": 0.5,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


def _fake_completion(
    content: str = "Hello!",
    model: str = "gpt-4o-mini",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> ChatCompletion:
    """Build a realistic ChatCompletion object for testing."""
    return ChatCompletion(
        id="chatcmpl-test-123",
        created=1700000000,
        model=model,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=content,
                ),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOpenAIClientSuccess:
    """Verify the happy-path behaviour with a mocked SDK."""

    async def test_returns_chat_completion(self) -> None:
        settings = _make_settings()
        client = OpenAIClient(settings)

        fake = _fake_completion("Hi there", model="gpt-4o-mini")

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=fake,
        ) as mock_create:
            result = await client.create_chat_completion(
                messages=[{"role": "user", "content": "Hello"}]
            )

        mock_create.assert_awaited_once()
        assert result.choices[0].message.content == "Hi there"
        assert result.model == "gpt-4o-mini"
        assert result.usage is not None
        assert result.usage.total_tokens == 15

    async def test_uses_configured_defaults(self) -> None:
        settings = _make_settings(
            openai_model="gpt-4o",
            openai_temperature=0.2,
            openai_max_tokens=512,
        )
        client = OpenAIClient(settings)

        fake = _fake_completion(model="gpt-4o")
        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=fake,
        ) as mock_create:
            await client.create_chat_completion(
                messages=[{"role": "user", "content": "test"}]
            )

        call_kwargs = mock_create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.2
        assert call_kwargs["max_tokens"] == 512

    async def test_overrides_take_precedence(self) -> None:
        settings = _make_settings()
        client = OpenAIClient(settings)

        fake = _fake_completion(model="gpt-4o")
        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=fake,
        ) as mock_create:
            await client.create_chat_completion(
                messages=[{"role": "user", "content": "test"}],
                model="gpt-4o",
                temperature=0.0,
                max_tokens=100,
            )

        call_kwargs = mock_create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.0
        assert call_kwargs["max_tokens"] == 100


class TestOpenAIClientErrors:
    """Verify that SDK exceptions are mapped to application exceptions."""

    def _make_client(self) -> OpenAIClient:
        return OpenAIClient(_make_settings())

    def _messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": "Hi"}]

    async def test_authentication_error(self) -> None:
        client = self._make_client()
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.headers = {}
        mock_response.json.return_value = {"error": {"message": "bad key"}}

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.AuthenticationError(
                message="bad key",
                response=mock_response,
                body={"error": {"message": "bad key"}},
            ),
        ):
            with pytest.raises(LLMAuthenticationError, match="Invalid or missing API key"):
                await client.create_chat_completion(self._messages())

    async def test_rate_limit_error(self) -> None:
        client = self._make_client()
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {}
        mock_response.json.return_value = {
            "error": {"message": "rate limited"}
        }

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.RateLimitError(
                message="rate limited",
                response=mock_response,
                body={"error": {"message": "rate limited"}},
            ),
        ):
            with pytest.raises(LLMRateLimitError, match="Rate limit exceeded"):
                await client.create_chat_completion(self._messages())

    async def test_timeout_error(self) -> None:
        client = self._make_client()
        mock_request = MagicMock()

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.APITimeoutError(request=mock_request),
        ):
            with pytest.raises(LLMTimeoutError, match="timed out"):
                await client.create_chat_completion(self._messages())

    async def test_bad_request_error(self) -> None:
        client = self._make_client()
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.headers = {}
        mock_response.json.return_value = {
            "error": {"message": "invalid model"}
        }

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.BadRequestError(
                message="invalid model",
                response=mock_response,
                body={"error": {"message": "invalid model"}},
            ),
        ):
            with pytest.raises(LLMInvalidRequestError, match="rejected"):
                await client.create_chat_completion(self._messages())

    async def test_server_error(self) -> None:
        client = self._make_client()
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.headers = {}
        mock_response.json.return_value = {
            "error": {"message": "internal"}
        }

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.InternalServerError(
                message="internal",
                response=mock_response,
                body={"error": {"message": "internal"}},
            ),
        ):
            with pytest.raises(LLMProviderError, match="status 500"):
                await client.create_chat_completion(self._messages())

    async def test_connection_error(self) -> None:
        client = self._make_client()
        mock_request = MagicMock()

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.APIConnectionError(request=mock_request),
        ):
            with pytest.raises(LLMProviderError, match="Could not connect"):
                await client.create_chat_completion(self._messages())

    async def test_unexpected_error_mapped_to_llm_error(self) -> None:
        client = self._make_client()

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=RuntimeError("unexpected failure"),
        ):
            with pytest.raises(LLMError, match="unexpected failure"):
                await client.create_chat_completion(self._messages())


def _fake_stream_chunk(
    content: str | None = None,
    *,
    role: str | None = None,
    finish_reason: str | None = None,
    empty_choices: bool = False,
) -> ChatCompletionChunk:
    """Build a realistic ChatCompletionChunk for streaming tests."""
    choices = (
        []
        if empty_choices
        else [
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(role=role, content=content),  # type: ignore[arg-type]
                finish_reason=finish_reason,  # type: ignore[arg-type]
            )
        ]
    )
    return ChatCompletionChunk(
        id="chatcmpl-stream-123",
        created=1700000000,
        model="gpt-4o-mini",
        object="chat.completion.chunk",
        choices=choices,
    )


class TestOpenAIClientStreaming:
    """Verify streaming token generation and exception mapping."""

    async def test_stream_yields_token_deltas_in_order(self) -> None:
        settings = _make_settings()
        client = OpenAIClient(settings)

        async def _mock_stream() -> AsyncGenerator[ChatCompletionChunk, None]:
            yield _fake_stream_chunk(role="assistant", content=None)
            yield _fake_stream_chunk(content="Hello")
            yield _fake_stream_chunk(content=", ")
            yield _fake_stream_chunk(empty_choices=True)
            yield _fake_stream_chunk(content="world!")
            yield _fake_stream_chunk(content=None, finish_reason="stop")

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=_mock_stream(),
        ) as mock_create:
            tokens = [
                token
                async for token in client.create_chat_completion_stream(
                    messages=[{"role": "user", "content": "Greet me"}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=128,
                )
            ]

        assert tokens == ["Hello", ", ", "world!"]
        call_kwargs = mock_create.call_args[1]
        assert call_kwargs["stream"] is True
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.1
        assert call_kwargs["max_tokens"] == 128

    async def test_stream_maps_initial_create_exception(self) -> None:
        client = OpenAIClient(_make_settings())
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {}
        mock_response.json.return_value = {"error": {"message": "rate limited"}}

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=openai.RateLimitError(
                message="rate limited",
                response=mock_response,
                body={"error": {"message": "rate limited"}},
            ),
        ):
            with pytest.raises(LLMRateLimitError, match="Rate limit exceeded"):
                async for _ in client.create_chat_completion_stream(
                    messages=[{"role": "user", "content": "Hi"}]
                ):
                    pass

    async def test_stream_maps_mid_stream_exception(self) -> None:
        client = OpenAIClient(_make_settings())
        mock_request = MagicMock()

        async def _failing_stream() -> AsyncGenerator[ChatCompletionChunk, None]:
            yield _fake_stream_chunk(content="Partial ")
            raise openai.APITimeoutError(request=mock_request)

        with patch.object(
            client._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=_failing_stream(),
        ):
            collected: list[str] = []
            with pytest.raises(LLMTimeoutError, match="timed out"):
                async for token in client.create_chat_completion_stream(
                    messages=[{"role": "user", "content": "Hi"}]
                ):
                    collected.append(token)

            assert collected == ["Partial "]


class TestOpenAIClientMockMode:
    """Verify deterministic offline mock mode when OPENAI_API_KEY=mock-key."""

    async def test_mock_completion_returns_grounded_response_without_sdk_call(self) -> None:
        settings = _make_settings(openai_api_key="mock-key")
        client = OpenAIClient(settings)

        assert client._mock_mode is True
        assert client._client is None

        result = await client.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Context Sources:\n"
                        "--- [Source 1] Document: facts.txt (Chunk #0) ---\n"
                        "The Helios Core reactor operates at 420 Kelvin."
                    ),
                },
                {"role": "user", "content": "What temperature does Helios Core operate at?"},
            ]
        )

        content = result.choices[0].message.content or ""
        assert "[Source 1]" in content
        assert "420 Kelvin" in content
        assert result.usage is not None
        assert result.usage.total_tokens > 0
        await client.close()

    async def test_mock_stream_yields_progressive_tokens_and_supports_multi_turn_summary(self) -> None:
        settings = _make_settings(openai_api_key="mock-key")
        client = OpenAIClient(settings)

        tokens = [
            tok
            async for tok in client.create_chat_completion_stream(
                messages=[
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Tell me about Mars."},
                    {
                        "role": "assistant",
                        "content": "Based on the workspace documents [Source 1], Mars has Olympus Mons. Its peak reaches 22 km.",
                    },
                    {"role": "user", "content": "Can you summarize what you just said in bullet points?"},
                ]
            )
        ]

        full_text = "".join(tokens)
        assert len(tokens) >= 3
        assert "- " in full_text
        assert "Olympus Mons" in full_text
        await client.close()
