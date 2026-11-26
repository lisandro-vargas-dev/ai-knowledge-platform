"""Tests for RAG streaming conversation persistence and sliding-window memory."""

from __future__ import annotations

import asyncio
import json
import uuid
import warnings
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.chat_service import ChatService
from app.config import Settings
from app.exceptions import LLMProviderError
from app.main import app
from app.routers.rag import get_rag_service
from app.schemas.chat import ChatCompletionResponse, ChatMessage, UsageInfo
from app.schemas.rag import RAGQueryRequest
from app.services import conversation_service
from app.services.rag_service import RAGService, estimate_tokens

pytestmark = pytest.mark.anyio


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class TestRAGStreamingMemory:
    """Integration tests verifying multi-turn persistence and memory windowing."""

    @pytest.fixture
    def captured_requests(self) -> list[Any]:
        return []

    @pytest.fixture
    def mock_streaming_chat(self, captured_requests: list[Any]) -> MagicMock:
        mock_svc = MagicMock(spec=ChatService)

        async def _stream_side_effect(request) -> AsyncGenerator[str, None]:
            captured_requests.append(request)
            turn_num = len(captured_requests)
            for tok in [f"Answer #{turn_num} ", "from [Source 1]."]:
                yield tok

        async def _complete_side_effect(request) -> ChatCompletionResponse:
            captured_requests.append(request)
            return ChatCompletionResponse(
                message="Non-stream grounded reply [Source 1].",
                model="mock-gpt",
                usage=UsageInfo(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            )

        mock_svc.stream = MagicMock(side_effect=_stream_side_effect)
        mock_svc.complete = AsyncMock(side_effect=_complete_side_effect)
        return mock_svc

    @pytest.fixture(autouse=True)
    def override_rag(self, mock_streaming_chat: MagicMock):
        settings = Settings(_env_file=None, chat_memory_window_size=4)  # type: ignore[call-arg]
        rag_svc = RAGService(chat_service=mock_streaming_chat, settings=settings)
        app.dependency_overrides[get_rag_service] = lambda: rag_svc
        yield rag_svc
        app.dependency_overrides.pop(get_rag_service, None)

    async def _create_workspace_with_doc(self, async_client: AsyncClient) -> str:
        ws_res = await async_client.post("/workspaces", json={"name": "Memory Mars WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        doc_content = (
            "Olympus Mons is a giant shield volcano on Mars, roughly 22 km tall. "
            "Valles Marineris is a vast canyon system stretching over 4,000 km."
        ).encode("utf-8")
        up_res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("mars_memory.txt", doc_content, "text/plain")},
        )
        assert up_res.status_code == 201
        return workspace_id

    async def test_stream_autocreates_conversation_persists_turns_citations_and_autotitle(
        self,
        async_client: AsyncClient,
        captured_requests: list[Any],
    ) -> None:
        workspace_id = await self._create_workspace_with_doc(async_client)
        long_q1 = "Tell me about Olympus Mons height and Valles Marineris canyon on Mars?"

        # Turn 1: omit conversation_id -> auto-creates thread and auto-titles to first 40 chars
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": long_q1, "top_k": 2},
        ) as resp1:
            assert resp1.status_code == 200
            conv_id = resp1.headers.get("x-conversation-id")
            assert conv_id is not None
            uuid.UUID(conv_id)
            body1 = (await resp1.aread()).decode("utf-8")

        events1 = _parse_sse_events(body1)
        assert events1[0][0] == "sources"
        assert events1[-1] == ("done", {"finish_reason": "stop"})
        expected_sources = events1[0][1]["sources"]
        assert len(expected_sources) >= 1

        # Verify persisted conversation, auto-title, user message, and assistant message + citations
        conv_res = await async_client.get(f"/conversations/{conv_id}")
        assert conv_res.status_code == 200
        conv_data = conv_res.json()
        assert conv_data["workspace_id"] == workspace_id
        assert conv_data["title"] == long_q1[:40]
        assert len(conv_data["messages"]) == 2

        assert conv_data["messages"][0]["role"] == "user"
        assert conv_data["messages"][0]["content"] == long_q1
        assert conv_data["messages"][0]["citations"] is None

        assert conv_data["messages"][1]["role"] == "assistant"
        assert conv_data["messages"][1]["content"] == "Answer #1 from [Source 1]."
        assert conv_data["messages"][1]["citations"] == expected_sources

        # Turn 2: pass conversation_id -> injects turn 1 history into LLM prompt & keeps title
        q2 = "How long is Valles Marineris?"
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": q2, "conversation_id": conv_id, "top_k": 2},
        ) as resp2:
            assert resp2.status_code == 200
            assert resp2.headers.get("x-conversation-id") == conv_id
            _ = await resp2.aread()

        assert len(captured_requests) == 2
        turn2_msgs = captured_requests[1].messages
        assert turn2_msgs[0].role == "system"
        assert [(m.role, m.content) for m in turn2_msgs[1:]] == [
            ("user", long_q1),
            ("assistant", "Answer #1 from [Source 1]."),
            ("user", q2),
        ]

        # Title remains fixed at turn 1 auto-title and 4 messages are persisted
        conv_after = (await async_client.get(f"/conversations/{conv_id}")).json()
        assert conv_after["title"] == long_q1[:40]
        assert len(conv_after["messages"]) == 4

    async def test_stream_enforces_sliding_window_memory_limit(
        self,
        async_client: AsyncClient,
        db_session: AsyncSession,
        captured_requests: list[Any],
        test_user: Any,
    ) -> None:
        """With window_size=4, only the last 4 historical messages precede the new question."""
        workspace_id = await self._create_workspace_with_doc(async_client)
        conv = await conversation_service.create_conversation(
            db_session,
            title="Window Test",
            workspace_id=uuid.UUID(workspace_id),
            owner_id=test_user.id,
        )
        for idx in range(6):
            role = "user" if idx % 2 == 0 else "assistant"
            await conversation_service.save_message(
                db_session, conv.id, role=role, content=f"History message {idx}"
            )
        await db_session.commit()

        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "Current question", "conversation_id": str(conv.id)},
        ) as resp:
            assert resp.status_code == 200
            _ = await resp.aread()

        sent_msgs = captured_requests[0].messages
        assert sent_msgs[0].role == "system"
        assert [(m.role, m.content) for m in sent_msgs[1:]] == [
            ("user", "History message 2"),
            ("assistant", "History message 3"),
            ("user", "History message 4"),
            ("assistant", "History message 5"),
            ("user", "Current question"),
        ]

    async def test_stream_rejects_conversation_from_other_workspace(
        self, async_client: AsyncClient
    ) -> None:
        ws_a = (await async_client.post("/workspaces", json={"name": "WS A"})).json()["id"]
        ws_b = (await async_client.post("/workspaces", json={"name": "WS B"})).json()["id"]
        conv_a = (
            await async_client.post("/conversations", json={"workspace_id": ws_a})
        ).json()["id"]

        res = await async_client.post(
            f"/workspaces/{ws_b}/rag/stream",
            json={"question": "Cross workspace attempt", "conversation_id": conv_a},
        )
        assert res.status_code == 404

    async def test_stream_error_and_disconnect_leave_no_hanging_transactions(
        self,
        async_client: AsyncClient,
        mock_streaming_chat: MagicMock,
    ) -> None:
        workspace_id = await self._create_workspace_with_doc(async_client)

        async def _failing_stream(request) -> AsyncGenerator[str, None]:
            yield "Partial "
            raise LLMProviderError("Provider crashed")

        mock_streaming_chat.stream = MagicMock(side_effect=_failing_stream)

        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "Trigger error mid stream"},
        ) as resp:
            assert resp.status_code == 200
            conv_id = resp.headers.get("x-conversation-id")
            assert conv_id is not None
            raw = (await resp.aread()).decode("utf-8")

        events = _parse_sse_events(raw)
        assert [name for name, _ in events] == ["sources", "token", "error"]

        # User message persisted cleanly, failed partial assistant message NOT persisted, DB healthy
        msgs = (await async_client.get(f"/conversations/{conv_id}/messages")).json()
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"

        # Simulate client cancellation mid-stream
        async def _cancelled_stream(request) -> AsyncGenerator[str, None]:
            yield "Before cancel "
            raise asyncio.CancelledError()

        mock_streaming_chat.stream = MagicMock(side_effect=_cancelled_stream)
        rag_svc = app.dependency_overrides[get_rag_service]()
        with pytest.raises(asyncio.CancelledError):
            async for _ in rag_svc.stream_rag_events(
                sources=[],
                messages=[ChatMessage(role="user", content="Cancel me")],
                request=RAGQueryRequest(question="Cancel me"),
                conversation_id=uuid.UUID(conv_id),
            ):
                pass

        # Verify database still responds cleanly after cancellation
        still_ok = await async_client.get(f"/conversations/{conv_id}")
        assert still_ok.status_code == 200
        assert len(still_ok.json()["messages"]) == 1

    async def test_non_streaming_rag_with_conversation_id_persists_turn(
        self, async_client: AsyncClient
    ) -> None:
        workspace_id = await self._create_workspace_with_doc(async_client)
        conv = (
            await async_client.post("/conversations", json={"workspace_id": workspace_id})
        ).json()
        conv_id = conv["id"]

        res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "Tell me about Mars", "conversation_id": conv_id},
        )
        assert res.status_code == 200

        detail = (await async_client.get(f"/conversations/{conv_id}")).json()
        assert detail["title"] == "Tell me about Mars"
        assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
        assert len(detail["messages"][1]["citations"]) >= 1

    async def test_stream_persists_search_mode_citation_metadata_across_turns(
        self, async_client: AsyncClient
    ) -> None:
        workspace_id = await self._create_workspace_with_doc(async_client)

        # Turn 1: hybrid mode
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={
                "question": "How tall is Olympus Mons?",
                "search_mode": "hybrid",
                "top_k": 2,
            },
        ) as resp1:
            assert resp1.status_code == 200
            conv_id = resp1.headers.get("x-conversation-id")
            assert conv_id is not None
            body1 = (await resp1.aread()).decode("utf-8")

        events1 = _parse_sse_events(body1)
        assert events1[0][1]["sources"][0]["match_type"] == "hybrid"
        assert events1[0][1]["sources"][0]["combined_score"] > 0.0

        # Turn 2: lexical mode on same conversation
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={
                "question": "Valles Marineris canyon",
                "conversation_id": conv_id,
                "search_mode": "lexical",
                "top_k": 2,
            },
        ) as resp2:
            assert resp2.status_code == 200
            body2 = (await resp2.aread()).decode("utf-8")

        events2 = _parse_sse_events(body2)
        assert events2[0][1]["sources"][0]["match_type"] == "lexical"

        conv_detail = (await async_client.get(f"/conversations/{conv_id}")).json()
        assistant_msgs = [m for m in conv_detail["messages"] if m["role"] == "assistant"]
        assert len(assistant_msgs) == 2
        assert assistant_msgs[0]["citations"][0]["match_type"] == "hybrid"
        assert assistant_msgs[1]["citations"][0]["match_type"] == "lexical"

    async def test_next_turn_after_interrupted_stream_coalesces_consecutive_user_messages(
        self,
        async_client: AsyncClient,
        mock_streaming_chat: MagicMock,
        captured_requests: list[Any],
    ) -> None:
        """Interrupted/cancelled streams leave an orphaned user turn; subsequent turns must not emit consecutive user roles."""
        workspace_id = await self._create_workspace_with_doc(async_client)

        async def _failing_once(request) -> AsyncGenerator[str, None]:
            captured_requests.append(request)
            yield "Partial "
            raise LLMProviderError("Upstream error before completion")

        original_stream = mock_streaming_chat.stream.side_effect
        mock_streaming_chat.stream = MagicMock(side_effect=_failing_once)

        # Turn 1 fails mid-stream after committing user message
        q1 = "What is Olympus Mons height?"
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": q1},
        ) as failed_resp:
            assert failed_resp.status_code == 200
            conv_id = failed_resp.headers.get("x-conversation-id")
            assert conv_id is not None
            _ = await failed_resp.aread()

        # Restore working stream for retry and follow-up
        mock_streaming_chat.stream = MagicMock(side_effect=original_stream)

        # Retry exact same question q1 -> must NOT duplicate user message in LLM prompt
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": q1, "conversation_id": conv_id},
        ) as retry_resp:
            assert retry_resp.status_code == 200
            _ = await retry_resp.aread()

        retry_messages = captured_requests[1].messages
        assert [m.role for m in retry_messages] == ["system", "user"]
        assert retry_messages[1].content == q1

        # Also test coalescing when two distinct consecutive user prompts occur in history
        rag_svc = app.dependency_overrides[get_rag_service]()
        prompt_msgs = rag_svc.build_grounded_prompt(
            question="Follow-up question",
            retrieved_chunks=[],
            history=[
                {"role": "user", "content": "Interrupted question A"},
                {"role": "user", "content": "Interrupted question B"},
            ],
        )
        assert [m.role for m in prompt_msgs] == ["system", "user"]
        assert prompt_msgs[1].content == (
            "Interrupted question A\n\nInterrupted question B\n\nFollow-up question"
        )

    async def test_persist_stream_completion_closes_isolated_session_on_cancelled_error(
        self,
        db_engine: AsyncEngine,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        base_factory = async_sessionmaker(
            bind=db_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
        session_events: list[str] = []

        def tracked_factory() -> AsyncSession:
            sess = base_factory()
            orig_rollback = sess.rollback
            orig_close = sess.close

            async def _tracked_rollback() -> None:
                session_events.append("rollback")
                await orig_rollback()

            async def _tracked_close() -> None:
                session_events.append("close")
                await orig_close()

            sess.rollback = _tracked_rollback  # type: ignore[method-assign]
            sess.close = _tracked_close  # type: ignore[method-assign]
            return sess

        async def _cancelled_save_message(*args: Any, **kwargs: Any) -> Any:
            raise asyncio.CancelledError("Simulated abrupt abort during persistence")

        monkeypatch.setattr(conversation_service, "save_message", _cancelled_save_message)
        rag_svc = RAGService()

        with pytest.raises(asyncio.CancelledError):
            await rag_svc._persist_stream_completion(
                session_factory=tracked_factory,  # type: ignore[arg-type]
                conversation_id=uuid.uuid4(),
                assistant_content="Partial",
                citations_payload=[],
                user_prompt="Prompt",
            )

        assert session_events == ["rollback", "close"]

    async def test_stream_byte_zero_abort_and_asgi_disconnect_emit_no_runtime_warnings(
        self,
        async_client: AsyncClient,
        mock_streaming_chat: MagicMock,
    ) -> None:
        workspace_id = await self._create_workspace_with_doc(async_client)
        inner_closed = False

        async def _slow_stream(request) -> AsyncGenerator[str, None]:
            nonlocal inner_closed
            try:
                yield "First token"
                await asyncio.sleep(5)
                yield "Second token"
            finally:
                inner_closed = True

        mock_streaming_chat.stream = MagicMock(side_effect=_slow_stream)
        rag_svc = app.dependency_overrides[get_rag_service]()

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", RuntimeWarning)

            # 1. Direct generator abort at byte 0 via aclose() before consuming any frame
            gen = rag_svc.stream_rag_events(
                sources=[],
                messages=[ChatMessage(role="user", content="Byte zero abort")],
                request=RAGQueryRequest(question="Byte zero abort"),
            )
            await gen.aclose()

            # 2. Abort right after sources frame (before tokens finish)
            gen2 = rag_svc.stream_rag_events(
                sources=[],
                messages=[ChatMessage(role="user", content="After sources abort")],
                request=RAGQueryRequest(question="After sources abort"),
            )
            first_frame = await anext(gen2)
            assert "event: sources" in first_frame
            second_frame = await anext(gen2)
            assert "event: token" in second_frame
            await gen2.aclose()
            assert inner_closed is True

            # 3. Simulated abrupt ASGI byte-0 http.disconnect through FastAPI app
            payload_bytes = json.dumps({"question": "Abrupt ASGI disconnect"}).encode("utf-8")
            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.1"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": f"/workspaces/{workspace_id}/rag/stream",
                "raw_path": f"/workspaces/{workspace_id}/rag/stream".encode("ascii"),
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload_bytes)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }
            req_sent = False
            sent_messages: list[dict[str, Any]] = []

            async def _receive() -> dict[str, Any]:
                nonlocal req_sent
                if not req_sent:
                    req_sent = True
                    return {"type": "http.request", "body": payload_bytes, "more_body": False}
                # Immediately signal client disconnect at byte 0 of response stream
                return {"type": "http.disconnect"}

            async def _send(message: dict[str, Any]) -> None:
                sent_messages.append(message)

            inner_closed = False
            await app(scope, _receive, _send)

        runtime_warnings = [w for w in recorded if issubclass(w.category, RuntimeWarning)]
        assert runtime_warnings == []

    async def test_build_grounded_prompt_prunes_oldest_history_beyond_token_budget(self) -> None:
        """Oldest turns should be dropped first while preserving chronological order within chat_memory_max_tokens."""
        settings = Settings(_env_file=None, chat_memory_max_tokens=120)  # type: ignore[call-arg]
        rag_svc = RAGService(settings=settings)

        # Each message is 200 chars -> 50 estimated tokens; 4 messages = 200 tokens (> 120 budget).
        history = [
            {"role": "user", "content": "1" * 200},
            {"role": "assistant", "content": "2" * 200},
            {"role": "user", "content": "3" * 200},
            {"role": "assistant", "content": "4" * 200},
        ]

        messages = rag_svc.build_grounded_prompt(
            question="Current question",
            retrieved_chunks=[],
            history=history,
        )

        # Only the newest 2 turns (50 + 50 = 100 tokens <= 120) fit in chronological order.
        assert [(m.role, m.content) for m in messages[1:]] == [
            ("user", "3" * 200),
            ("assistant", "4" * 200),
            ("user", "Current question"),
        ]
        history_tokens = sum(estimate_tokens(m.content) for m in messages[1:-1])
        assert history_tokens <= settings.chat_memory_max_tokens

    async def test_build_grounded_prompt_prunes_oversized_history_message_without_breaking_structure(
        self,
    ) -> None:
        """A single oversized history turn exceeding chat_memory_max_tokens is pruned cleanly."""
        settings = Settings(_env_file=None, chat_memory_max_tokens=100)  # type: ignore[call-arg]
        rag_svc = RAGService(settings=settings)

        # Case 1: Only oversized turn in history (> 100 tokens)
        messages_only_huge = rag_svc.build_grounded_prompt(
            question="Follow-up question",
            retrieved_chunks=[],
            history=[{"role": "user", "content": "X" * 2000}],
        )
        assert [m.role for m in messages_only_huge] == ["system", "user"]
        assert messages_only_huge[1].content == "Follow-up question"

        # Case 2: Old oversized turn followed by small recent turns
        messages_old_huge = rag_svc.build_grounded_prompt(
            question="Latest question",
            retrieved_chunks=[],
            history=[
                {"role": "user", "content": "Z" * 2000},
                {"role": "assistant", "content": "Brief answer."},
                {"role": "user", "content": "Brief follow-up."},
                {"role": "assistant", "content": "Brief follow-up answer."},
            ],
        )
        assert [(m.role, m.content) for m in messages_old_huge[1:]] == [
            ("assistant", "Brief answer."),
            ("user", "Brief follow-up."),
            ("assistant", "Brief follow-up answer."),
            ("user", "Latest question"),
        ]

    async def test_stream_enforces_token_budget_even_within_message_window_size(
        self,
        async_client: AsyncClient,
        db_session: AsyncSession,
        mock_streaming_chat: MagicMock,
        captured_requests: list[Any],
        test_user: Any,
    ) -> None:
        """With a large message window, chat_memory_max_tokens still prevents prompt overflow."""
        tight_settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            chat_memory_window_size=10,
            chat_memory_max_tokens=100,
        )
        tight_rag = RAGService(chat_service=mock_streaming_chat, settings=tight_settings)
        app.dependency_overrides[get_rag_service] = lambda: tight_rag

        workspace_id = await self._create_workspace_with_doc(async_client)
        conv = await conversation_service.create_conversation(
            db_session,
            title="Token Budget WS",
            workspace_id=uuid.UUID(workspace_id),
            owner_id=test_user.id,
        )
        # 4 messages of 180 chars (45 tokens each = 180 tokens total > 100 budget)
        await conversation_service.save_message(
            db_session, conv.id, role="user", content="A" * 180
        )
        await conversation_service.save_message(
            db_session, conv.id, role="assistant", content="B" * 180
        )
        await conversation_service.save_message(
            db_session, conv.id, role="user", content="C" * 180
        )
        await conversation_service.save_message(
            db_session, conv.id, role="assistant", content="D" * 180
        )
        await db_session.commit()

        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "Newest question", "conversation_id": str(conv.id)},
        ) as resp:
            assert resp.status_code == 200
            _ = await resp.aread()

        sent_msgs = captured_requests[0].messages
        assert sent_msgs[0].role == "system"
        assert [(m.role, m.content) for m in sent_msgs[1:]] == [
            ("user", "C" * 180),
            ("assistant", "D" * 180),
            ("user", "Newest question"),
        ]

    async def test_asgi_mid_stream_disconnect_completes_async_cleanup_without_warnings(
        self,
        async_client: AsyncClient,
    ) -> None:
        """Async upstream cleanup inside finally blocks must complete even under anyio cancellation."""
        from types import SimpleNamespace
        from app.llm_client import OpenAIClient

        workspace_id = await self._create_workspace_with_doc(async_client)

        class _FakeUpstreamStream:
            def __init__(self) -> None:
                self.index = 0
                self.closed = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.index == 0:
                    self.index += 1
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="First token ")
                            )
                        ]
                    )
                await asyncio.sleep(5)
                raise StopAsyncIteration

            async def close(self) -> None:
                await asyncio.sleep(0)
                self.closed = True

        upstream_stream = _FakeUpstreamStream()
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create = AsyncMock(return_value=upstream_stream)
        real_rag = RAGService(
            chat_service=ChatService(OpenAIClient(Settings(_env_file=None), client=mock_sdk)),  # type: ignore[call-arg]
            settings=Settings(_env_file=None),  # type: ignore[call-arg]
        )
        app.dependency_overrides[get_rag_service] = lambda: real_rag

        payload_bytes = json.dumps({"question": "Mid-stream ASGI disconnect"}).encode("utf-8")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.1"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": f"/workspaces/{workspace_id}/rag/stream",
            "raw_path": f"/workspaces/{workspace_id}/rag/stream".encode("ascii"),
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        req_sent = False
        token_sent = asyncio.Event()

        async def _receive() -> dict[str, Any]:
            nonlocal req_sent
            if not req_sent:
                req_sent = True
                return {"type": "http.request", "body": payload_bytes, "more_body": False}
            await token_sent.wait()
            return {"type": "http.disconnect"}

        async def _send(message: dict[str, Any]) -> None:
            if (
                message["type"] == "http.response.body"
                and b"event: token" in message.get("body", b"")
            ):
                token_sent.set()

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", RuntimeWarning)
            await app(scope, _receive, _send)

        runtime_warnings = [w for w in recorded if issubclass(w.category, RuntimeWarning)]
        assert runtime_warnings == []
        assert upstream_stream.closed is True


from collections.abc import AsyncGenerator as _SMAsyncGenerator
from unittest.mock import MagicMock as _SMMagicMock
from unittest.mock import patch as _SMpatch

from sqlalchemy import select as _sm_select

from app.models.conversation import (
    ChatMessage as _SMChatMessageModel,
    Conversation as _SMConversationModel,
)
from app.models.workspace import Workspace as _SMWorkspaceModel
from app.schemas.chat import ChatMessage as _SMChatMessageSchema
from app.schemas.rag import (
    RAGMetrics as _SMRAGMetrics,
    RAGQueryRequest as _SMRAGQueryRequest,
    RAGSourceCitation as _SMRAGSourceCitation,
)
from app.services.rag_service import RAGService as _SMRAGService


class TestOPRAGStreamingResilience:
    """Tests for SSE citation sanitization, retry deduplication, and non-fatal DB persistence."""

    async def test_stream_rag_events_sanitizes_split_citations_across_tokens(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = _SMWorkspaceModel(name="Stream Citation WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        conv = _SMConversationModel(workspace_id=ws.id, owner_id=test_user.id)
        db_session.add(conv)
        await db_session.flush()
        user_msg = _SMChatMessageModel(
            conversation_id=conv.id, role="user", content="Explain Mars"
        )
        db_session.add(user_msg)
        await db_session.commit()

        async def _split_citation_tokens(_req: Any) -> _SMAsyncGenerator[str, None]:
            for tok in ["Mars is ", "red [Sou", "rce 1] and", " blue [Sou", "rce 99]."]:
                yield tok

        mock_chat = _SMMagicMock()
        mock_chat.stream = _SMMagicMock(side_effect=_split_citation_tokens)
        rag = _SMRAGService(chat_service=mock_chat)

        source = _SMRAGSourceCitation(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            document_name="mars.txt",
            chunk_index=1,
            content="Mars has red iron oxide dust.",
            similarity_score=0.95,
        )

        # Build an async session factory bound to the same engine as db_session
        from sqlalchemy.ext.asyncio import AsyncEngine as _AE, AsyncSession as _AS, async_sessionmaker as _asm

        assert isinstance(db_session.bind, _AE)
        factory = _asm(bind=db_session.bind, class_=_AS, expire_on_commit=False)

        frames = [
            frame
            async for frame in rag.stream_rag_events(
                sources=[source],
                messages=[_SMChatMessageSchema(role="user", content="Explain Mars")],
                request=_SMRAGQueryRequest(question="Explain Mars"),
                conversation_id=conv.id,
                user_prompt="Explain Mars",
                session_factory=factory,
            )
        ]

        parsed: list[tuple[str, dict[str, Any]]] = []
        for frame in frames:
            lines = [ln for ln in frame.strip().splitlines() if ln]
            ev = lines[0].removeprefix("event: ").strip()
            payload = json.loads(lines[1].removeprefix("data: ").strip())
            parsed.append((ev, payload))

        streamed_text = "".join(
            p["token"] for ev, p in parsed if ev == "token"
        )
        assert "[Source 1]" in streamed_text
        assert "[Source 99]" not in streamed_text

        metrics_ev = next(p for ev, p in parsed if ev == "metrics")
        metrics = _SMRAGMetrics.model_validate(metrics_ev)
        assert metrics.invalid_citations_stripped >= 1
        assert parsed[-1][0] == "done"

        conv_id = conv.id
        db_session.expire_all()
        msgs = list(
            (
                await db_session.execute(
                    _sm_select(_SMChatMessageModel)
                    .where(_SMChatMessageModel.conversation_id == conv_id)
                    .order_by(_SMChatMessageModel.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        assert len(msgs) == 2
        assert "[Source 1]" in msgs[1].content
        assert "[Source 99]" not in msgs[1].content

    async def test_prepare_rag_stream_retry_does_not_duplicate_pending_user_message(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = _SMWorkspaceModel(name="Retry Dedup WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        conv = _SMConversationModel(workspace_id=ws.id, owner_id=test_user.id)
        db_session.add(conv)
        await db_session.flush()
        db_session.add(
            _SMChatMessageModel(
                conversation_id=conv.id,
                role="user",
                content="Retry this exact prompt?",
            )
        )
        await db_session.commit()

        rag = _SMRAGService()
        await rag.prepare_rag_stream_with_telemetry(
            session=db_session,
            workspace_id=ws.id,
            request=_SMRAGQueryRequest(
                question="Retry this exact prompt?",
                conversation_id=conv.id,
                search_mode="lexical",
            ),
            owner_id=test_user.id,
        )

        rows = list(
            (
                await db_session.execute(
                    _sm_select(_SMChatMessageModel).where(
                        _SMChatMessageModel.conversation_id == conv.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1
        assert rows[0].role == "user"
        assert rows[0].content == "Retry this exact prompt?"

    async def test_stream_persistence_failure_still_emits_metrics_and_done(
        self,
    ) -> None:
        async def _tokens(_req: Any) -> _SMAsyncGenerator[str, None]:
            yield "Grounded answer [Source 1]."

        mock_chat = _SMMagicMock()
        mock_chat.stream = _SMMagicMock(side_effect=_tokens)
        rag = _SMRAGService(chat_service=mock_chat)

        source = _SMRAGSourceCitation(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            document_name="doc.txt",
            chunk_index=1,
            content="Grounded answer content.",
            similarity_score=0.90,
        )

        with _SMpatch.object(
            rag,
            "_persist_stream_completion",
            side_effect=RuntimeError("transient db lock"),
        ):
            frames = [
                frame
                async for frame in rag.stream_rag_events(
                    sources=[source],
                    messages=[_SMChatMessageSchema(role="user", content="Q?")],
                    request=_SMRAGQueryRequest(question="Q?"),
                    conversation_id=uuid.uuid4(),
                    user_prompt="Q?",
                )
            ]

        events = [
            frame.splitlines()[0].removeprefix("event: ").strip()
            for frame in frames
        ]
        assert "sources" in events
        assert "token" in events
        assert "error" not in events
        assert events[-2:] == ["metrics", "done"]
