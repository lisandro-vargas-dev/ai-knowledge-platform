"""Chat completion service layer.

Orchestrates the flow between validated API requests, the LLM client,
and structured API responses.  This module owns the business logic
but not HTTP concerns.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import AsyncGenerator

import anyio
from openai.types.chat import ChatCompletion

from app.llm_client import OpenAIClient
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    UsageInfo,
)

logger = logging.getLogger(__name__)


class ChatService:
    """Stateless service that processes chat completion requests."""

    def __init__(self, client: OpenAIClient) -> None:
        self._client = client

    def _to_message_dicts(
        self, request: ChatCompletionRequest
    ) -> list[dict[str, str]]:
        """Serialize schema messages into provider-compatible role/content dicts."""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages
        ]

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Execute a chat completion asynchronously and return a structured response.

        Parameters
        ----------
        request:
            Validated incoming request with messages and optional overrides.

        Returns
        -------
        ChatCompletionResponse
            The assistant's message, resolved model name, and usage info.
        """
        messages = self._to_message_dicts(request)

        completion: ChatCompletion = await self._client.create_chat_completion(
            messages=messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        # Extract the assistant message text.
        choice = completion.choices[0]
        assistant_text = choice.message.content or ""

        # Build usage info when the provider supplies it.
        usage: UsageInfo | None = None
        if completion.usage:
            usage = UsageInfo(
                prompt_tokens=getattr(completion.usage, "prompt_tokens", None) or 0,
                completion_tokens=getattr(completion.usage, "completion_tokens", None) or 0,
                total_tokens=getattr(completion.usage, "total_tokens", None) or 0,
            )

        return ChatCompletionResponse(
            message=assistant_text,
            model=completion.model,
            usage=usage,
        )

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncGenerator[str, None]:
        """Execute a streaming chat completion asynchronously, yielding token deltas."""
        messages = self._to_message_dicts(request)
        token_stream = self._client.create_chat_completion_stream(
            messages=messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        try:
            async for token in token_stream:
                yield token
        finally:
            aclose = getattr(token_stream, "aclose", None)
            if callable(aclose):
                with anyio.CancelScope(shield=True):
                    try:
                        close_res = aclose()
                        if inspect.isawaitable(close_res):
                            await close_res
                    except Exception:
                        logger.debug("Ignoring error closing client token stream", exc_info=True)
