"""OpenAI API client wrapper.

Encapsulates HTTP communication with the OpenAI-compatible API,
including timeout, retry, error classification, and usage logging.

This module depends only on the ``openai`` SDK and application
configuration — it does not know about FastAPI or HTTP endpoints.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

import anyio
import openai
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage

from app.config import Settings, is_mock_api_key
from app.exceptions import map_openai_exception

logger = logging.getLogger(__name__)

_MOCK_SOURCE_PATTERN = re.compile(
    r"---\s*(\[Source\s+\d+\])[^\n]*---\s*\n(.*?)(?=\n---\s*\[Source\s+\d+\]|\Z)",
    re.DOTALL,
)
_MOCK_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "which",
        "when", "where", "who", "how", "does", "have", "has", "are", "was",
        "were", "can", "you", "your", "about", "into", "just", "said",
    }
)


class OpenAIClient:
    """Thin async wrapper around the OpenAI Python SDK.

    Responsibilities:
    - Build and hold a configured ``openai.AsyncOpenAI`` instance.
    - Provide deterministic local mock completions when a mock API key is configured.
    - Translate SDK exceptions into application-level exceptions.
    - Log usage information when available.
    """

    def __init__(
        self,
        settings: Settings,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self._settings = settings
        self._mock_mode = client is None and is_mock_api_key(settings.openai_api_key)
        self._client: openai.AsyncOpenAI | None = (
            None
            if self._mock_mode
            else (
                client
                or openai.AsyncOpenAI(
                    api_key=settings.openai_api_key or "sk-placeholder-not-a-real-key",
                    base_url=settings.openai_base_url,
                    timeout=settings.openai_timeout_seconds,
                    max_retries=settings.openai_max_retries,
                )
            )
        )

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        if self._client is not None:
            await self._client.close()

    @staticmethod
    def _build_mock_response(messages: list[dict[str, str]]) -> str:
        """Generate a deterministic, context-aware response for mock mode."""
        system_text = "\n".join(
            m.get("content", "") for m in messages if m.get("role") == "system"
        )
        assistant_turns = [
            m.get("content", "").strip()
            for m in messages
            if m.get("role") == "assistant" and m.get("content", "").strip()
        ]
        user_turns = [
            m.get("content", "").strip()
            for m in messages
            if m.get("role") == "user" and m.get("content", "").strip()
        ]
        question = user_turns[-1] if user_turns else ""
        q_lower = question.lower()

        if assistant_turns and any(
            kw in q_lower
            for kw in ("summarize", "summary", "bullet", "what you just said", "recap", "earlier")
        ):
            previous_reply = assistant_turns[-1]
            cleaned = re.sub(
                r"^Based on the workspace documents(?:\s+\[Source\s+\d+\])?,?\s*",
                "",
                previous_reply,
            ).strip()
            raw_parts = [
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
                if part.strip()
            ]
            bullets = raw_parts[:4] if raw_parts else [previous_reply]
            bullet_lines = "\n".join(f"- {item}" for item in bullets)
            return f"Here is a summary of the previous response:\n{bullet_lines}"

        sources = _MOCK_SOURCE_PATTERN.findall(system_text)
        if sources:
            from app.services.lexical_search_service import DEFAULT_STOPWORDS, fold_accents

            folded_q = fold_accents(q_lower).lower()
            query_terms = {
                word
                for word in re.findall(r"\w+", folded_q)
                if len(word) >= 3
                and word not in _MOCK_STOPWORDS
                and word not in DEFAULT_STOPWORDS
            }
            ranked_sources: list[tuple[int, str, str]] = []
            for label, body in sources:
                body_words = set(re.findall(r"\w+", fold_accents(body).lower()))
                overlap = len(query_terms & body_words)
                ranked_sources.append((overlap, label, body.strip()))
            ranked_sources.sort(key=lambda item: item[0], reverse=True)

            _, top_label, top_body = ranked_sources[0]
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", top_body)
                if s.strip()
            ]
            if query_terms and len(sentences) > 1:
                matching = [
                    s for s in sentences if query_terms & set(re.findall(r"\w+", s.lower()))
                ]
                selected = matching[:2] if matching else sentences[:2]
            else:
                selected = sentences[:2]
            excerpt = " ".join(selected) if selected else top_body[:280]
            return f"Based on the workspace documents {top_label}, {excerpt}"

        if "no relevant documents or information were found" in system_text.lower():
            return (
                "No relevant information was found in the workspace documents to "
                "answer this question."
            )

        return (
            f"Mock response for: {question}"
            if question
            else "Mock assistant response ready."
        )

    def _build_completion_params(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Resolve model configuration overrides and build SDK request params."""
        resolved_model = model or self._settings.openai_model
        resolved_temperature = (
            temperature if temperature is not None else self._settings.openai_temperature
        )
        resolved_max_tokens = max_tokens or self._settings.openai_max_tokens

        return {
            "model": resolved_model,
            "messages": messages,
            "temperature": resolved_temperature,
            "max_tokens": resolved_max_tokens,
        }

    async def create_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        """Send an async chat completion request to the provider.

        Parameters
        ----------
        messages:
            List of ``{"role": ..., "content": ...}`` dicts.
        model:
            Model identifier override; falls back to configured default.
        temperature:
            Sampling temperature override.
        max_tokens:
            Maximum tokens override.

        Returns
        -------
        ChatCompletion
            The parsed provider response.

        Raises
        ------
        LLMAuthenticationError
            API key missing or rejected.
        LLMRateLimitError
            Rate limit or quota exceeded.
        LLMTimeoutError
            Request timed out.
        LLMInvalidRequestError
            The provider rejected the request payload.
        LLMProviderError
            Unexpected provider-side error.
        LLMError
            Any other unexpected provider error.
        """
        params = self._build_completion_params(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        logger.info(
            "Sending chat completion request: model=%s, messages=%d, "
            "temperature=%.2f, max_tokens=%d, mock=%s",
            params["model"],
            len(messages),
            params["temperature"],
            params["max_tokens"],
            self._mock_mode,
        )

        if self._mock_mode:
            content = self._build_mock_response(messages)
            prompt_tokens = max(
                1, sum((len(m.get("content", "")) + 3) // 4 for m in messages)
            )
            completion_tokens = max(1, (len(content) + 3) // 4)
            return ChatCompletion(
                id=f"chatcmpl-mock-{int(time.time() * 1000)}",
                created=int(time.time()),
                model=params["model"],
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

        assert self._client is not None
        try:
            response = await self._client.chat.completions.create(**params)
        except Exception as exc:
            raise map_openai_exception(exc, operation="chat completion") from exc

        # Log usage when the provider includes it.
        if response.usage:
            prompt_tokens = getattr(response.usage, "prompt_tokens", None) or 0
            completion_tokens = getattr(response.usage, "completion_tokens", None) or 0
            total_tokens = getattr(response.usage, "total_tokens", None) or 0
            logger.info(
                "Usage — prompt: %d, completion: %d, total: %d tokens",
                prompt_tokens,
                completion_tokens,
                total_tokens,
            )

        return response

    async def create_chat_completion_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream chat completion token deltas asynchronously from the provider."""
        params = self._build_completion_params(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        params["stream"] = True

        logger.info(
            "Sending streaming chat completion request: model=%s, messages=%d, "
            "temperature=%.2f, max_tokens=%d, mock=%s",
            params["model"],
            len(messages),
            params["temperature"],
            params["max_tokens"],
            self._mock_mode,
        )

        if self._mock_mode:
            content = self._build_mock_response(messages)
            tokens = re.findall(r"\S+\s*", content) or [content]
            for token in tokens:
                await asyncio.sleep(0.015)
                yield token
            return

        assert self._client is not None
        stream = None
        try:
            stream = await self._client.chat.completions.create(**params)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    yield content
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as exc:
            raise map_openai_exception(
                exc, operation="streaming chat completion"
            ) from exc
        finally:
            if stream is not None:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    with anyio.CancelScope(shield=True):
                        try:
                            close_res = close_fn()
                            if inspect.isawaitable(close_res):
                                await close_res
                        except Exception:
                            logger.debug("Ignoring error closing upstream stream", exc_info=True)
