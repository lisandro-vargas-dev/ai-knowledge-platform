"""Unit and integration tests for RAG observability, telemetry, and performance metrics."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat_service import ChatService
from app.main import app
from app.models.conversation import ChatMessage
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.routers.rag import get_rag_service
from app.schemas.chat import ChatCompletionResponse, ChatMessage as ChatMessageSchema, UsageInfo
from app.schemas.rag import RAGMetrics, RAGQueryRequest
from app.services.hybrid_search_service import HybridSearchService
from app.services.lexical_search_service import LexicalSearchService
from app.services.rag_service import RAGService
from app.services.rerank_service import RerankService
from app.services.vector_search_service import SearchResult, VectorSearchService

pytestmark = pytest.mark.anyio

EXPECTED_METRIC_KEYS = {
    "dense_retrieval_ms",
    "lexical_retrieval_ms",
    "rerank_ms",
    "total_retrieval_ms",
    "ttft_ms",
    "llm_generation_ms",
    "total_duration_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "tokens_per_second",
    "chunks_retrieved",
    "search_mode",
    "query_type",
    "planner_mode",
    "sub_queries",
    "planning_ms",
    "candidates_retrieved",
    "reranked_count",
    "neighbor_expanded_count",
    "chunk_zero_injected",
    "invalid_citations_stripped",
}


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE text response into ordered (event_name, json_payload) pairs."""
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


async def _seed_workspace_doc(
    db_session: AsyncSession,
    filename: str = "telemetry_mars.txt",
    content: str = "Olympus Mons is a giant shield volcano on Mars reaching 22 km in height.",
) -> tuple[Workspace, DocumentChunk]:
    """Seed an indexed workspace document chunk without external network calls."""
    ws = Workspace(name="Telemetry Test WS")
    db_session.add(ws)
    await db_session.flush()

    doc = Document(
        workspace_id=ws.id,
        filename=filename,
        file_type="txt",
        status="indexed",
    )
    db_session.add(doc)
    await db_session.flush()

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content=content,
        char_count=len(content),
        token_count=len(content.split()),
    )
    db_session.add(chunk)
    await db_session.commit()
    return ws, chunk


class TestHybridSearchTelemetry:
    """Verify HybridSearchService stage timing instrumentation across modes."""

    async def test_search_with_metrics_records_non_negative_timings_per_mode(
        self, db_session: AsyncSession
    ) -> None:
        ws, chunk = await _seed_workspace_doc(db_session)

        mock_vector = MagicMock(spec=VectorSearchService)
        mock_vector.similarity_search = AsyncMock(
            return_value=[
                SearchResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_name="telemetry_mars.txt",
                    content=chunk.content,
                    similarity_score=0.91,
                    chunk_index=0,
                )
            ]
        )

        service = HybridSearchService(
            session=db_session,
            vector_search_service=mock_vector,
            lexical_search_service=LexicalSearchService(),
            rerank_service=RerankService(),
        )

        # Hybrid mode populates dense, lexical, rerank, and total timings
        hybrid_chunks, hybrid_metrics = await service.search_with_metrics(
            workspace_id=ws.id,
            query="Olympus Mons volcano Mars",
            top_k=3,
            search_mode="hybrid",
        )
        assert len(hybrid_chunks) == 1
        assert hybrid_metrics["search_mode"] == "hybrid"
        assert hybrid_metrics["chunks_retrieved"] == 1
        assert hybrid_metrics["dense_retrieval_ms"] >= 0.0
        assert hybrid_metrics["lexical_retrieval_ms"] >= 0.0
        assert hybrid_metrics["rerank_ms"] >= 0.0
        assert hybrid_metrics["total_retrieval_ms"] >= 0.0

        # Semantic mode zeroes lexical and rerank timings
        sem_chunks, sem_metrics = await service.search_with_metrics(
            workspace_id=ws.id,
            query="Olympus Mons volcano",
            top_k=3,
            search_mode="semantic",
        )
        assert len(sem_chunks) == 1
        assert sem_metrics["search_mode"] == "semantic"
        assert sem_metrics["dense_retrieval_ms"] >= 0.0
        assert sem_metrics["lexical_retrieval_ms"] == 0.0
        assert sem_metrics["rerank_ms"] == 0.0
        assert sem_metrics["total_retrieval_ms"] >= 0.0

        # Lexical mode zeroes dense and rerank timings
        lex_chunks, lex_metrics = await service.search_with_metrics(
            workspace_id=ws.id,
            query="Olympus Mons",
            top_k=3,
            search_mode="lexical",
        )
        assert len(lex_chunks) == 1
        assert lex_metrics["search_mode"] == "lexical"
        assert lex_metrics["dense_retrieval_ms"] == 0.0
        assert lex_metrics["lexical_retrieval_ms"] >= 0.0
        assert lex_metrics["rerank_ms"] == 0.0
        assert lex_metrics["total_retrieval_ms"] >= 0.0

        # top_k <= 0 edge case
        empty_chunks, empty_metrics = await service.search_with_metrics(
            workspace_id=ws.id,
            query="Olympus",
            top_k=0,
            search_mode="hybrid",
        )
        assert empty_chunks == []
        assert empty_metrics["chunks_retrieved"] == 0
        assert empty_metrics["total_retrieval_ms"] >= 0.0


class TestRAGStreamingTelemetry:
    """Integration tests for SSE metrics emission, TTFT, token accounting, and DB persistence."""

    @pytest.fixture
    def mock_chat_service(self) -> MagicMock:
        mock_svc = MagicMock(spec=ChatService)

        async def _stream_side_effect(request: Any) -> AsyncGenerator[str, None]:
            for tok in ["Olympus ", "Mons ", "is ", "22 km ", "tall [Source 1]."]:
                await asyncio.sleep(0.002)
                yield tok

        async def _complete_side_effect(request: Any) -> ChatCompletionResponse:
            return ChatCompletionResponse(
                message="Olympus Mons is 22 km tall [Source 1].",
                model="mock-gpt-telemetry",
                usage=UsageInfo(prompt_tokens=45, completion_tokens=9, total_tokens=54),
            )

        mock_svc.stream = MagicMock(side_effect=_stream_side_effect)
        mock_svc.complete = AsyncMock(side_effect=_complete_side_effect)
        return mock_svc

    @pytest.fixture(autouse=True)
    def override_rag(self, mock_chat_service: MagicMock):
        rag_svc = RAGService(chat_service=mock_chat_service)
        app.dependency_overrides[get_rag_service] = lambda: rag_svc
        yield rag_svc
        app.dependency_overrides.pop(get_rag_service, None)

    async def _upload_sample_doc(self, async_client: AsyncClient) -> str:
        ws_res = await async_client.post("/workspaces", json={"name": "Telemetry Stream WS"})
        assert ws_res.status_code == 201
        ws_id = ws_res.json()["id"]

        up_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={
                "file": (
                    "mars_telemetry.txt",
                    b"Olympus Mons is the tallest shield volcano on Mars at roughly 22 km.",
                    "text/plain",
                )
            },
        )
        assert up_res.status_code == 201
        return ws_id

    async def test_stream_emits_metrics_before_done_and_persists_to_db(
        self,
        async_client: AsyncClient,
        db_session: AsyncSession,
    ) -> None:
        ws_id = await self._upload_sample_doc(async_client)

        async with async_client.stream(
            "POST",
            f"/workspaces/{ws_id}/rag/stream",
            json={
                "question": "How tall is Olympus Mons?",
                "search_mode": "hybrid",
                "top_k": 3,
            },
        ) as resp:
            assert resp.status_code == 200
            conv_id = resp.headers.get("x-conversation-id")
            assert conv_id is not None
            raw_body = (await resp.aread()).decode("utf-8")

        events = _parse_sse_events(raw_body)
        event_names = [name for name, _ in events]
        assert event_names[0] == "sources"
        assert "token" in event_names
        assert event_names[-2] == "metrics"
        assert event_names[-1] == "done"

        metrics_payload = events[-2][1]
        assert set(metrics_payload.keys()) == EXPECTED_METRIC_KEYS
        validated = RAGMetrics.model_validate(metrics_payload)

        assert validated.dense_retrieval_ms >= 0.0
        assert validated.lexical_retrieval_ms >= 0.0
        assert validated.rerank_ms >= 0.0
        assert validated.total_retrieval_ms >= 0.0
        assert validated.ttft_ms > 0.0
        assert validated.llm_generation_ms >= 0.0
        assert validated.total_duration_ms >= validated.ttft_ms
        assert validated.prompt_tokens > 0
        assert validated.completion_tokens >= 5
        assert validated.total_tokens == validated.prompt_tokens + validated.completion_tokens
        assert validated.tokens_per_second >= 0.0
        assert validated.chunks_retrieved >= 1
        assert validated.search_mode == "hybrid"
        assert validated.query_type == "factual"
        assert validated.planner_mode == "heuristic"
        assert isinstance(validated.sub_queries, list) and len(validated.sub_queries) >= 1
        assert validated.planning_ms >= 0.0
        assert validated.candidates_retrieved >= validated.reranked_count >= 1
        assert validated.neighbor_expanded_count >= 0
        assert isinstance(validated.chunk_zero_injected, bool)
        assert validated.invalid_citations_stripped >= 0

        # Verify persisted ChatMessage.metrics column in DB
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.conversation_id == uuid.UUID(conv_id))
            .order_by(ChatMessage.created_at.asc())
        )
        db_messages = list((await db_session.execute(stmt)).scalars().all())
        assert len(db_messages) == 2
        assert db_messages[0].role == "user"
        assert db_messages[0].metrics is None
        assert db_messages[1].role == "assistant"
        assert db_messages[1].metrics == metrics_payload

        # Verify GET /conversations/{id} and GET /conversations/{id}/messages include metrics
        conv_detail_res = await async_client.get(f"/conversations/{conv_id}")
        assert conv_detail_res.status_code == 200
        conv_detail = conv_detail_res.json()
        assert conv_detail["messages"][0]["metrics"] is None
        assert conv_detail["messages"][1]["metrics"] == metrics_payload

        msgs_res = await async_client.get(f"/conversations/{conv_id}/messages")
        assert msgs_res.status_code == 200
        assert msgs_res.json()[1]["metrics"] == metrics_payload

    async def test_stream_handles_zero_tokens_without_division_by_zero(
        self,
        override_rag: RAGService,
        mock_chat_service: MagicMock,
    ) -> None:
        async def _empty_stream(request: Any) -> AsyncGenerator[str, None]:
            if False:
                yield ""

        mock_chat_service.stream = MagicMock(side_effect=_empty_stream)

        frames = [
            frame
            async for frame in override_rag.stream_rag_events(
                sources=[],
                messages=[ChatMessageSchema(role="user", content="Empty token stream check")],
                request=RAGQueryRequest(question="Empty token stream check"),
            )
        ]
        events = _parse_sse_events("".join(frames))
        assert [name for name, _ in events] == ["sources", "metrics", "done"]
        metrics = RAGMetrics.model_validate(events[1][1])
        assert metrics.ttft_ms == 0.0
        assert metrics.llm_generation_ms == 0.0
        assert metrics.completion_tokens == 0
        assert metrics.tokens_per_second == 0.0
        assert metrics.chunks_retrieved == 0

    async def test_non_streaming_rag_populates_and_persists_metrics(
        self,
        async_client: AsyncClient,
    ) -> None:
        ws_id = await self._upload_sample_doc(async_client)
        conv_id = (
            await async_client.post("/conversations", json={"workspace_id": ws_id})
        ).json()["id"]

        res = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "How tall is Olympus Mons?",
                "conversation_id": conv_id,
                "search_mode": "lexical",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["metrics"] is not None
        metrics = RAGMetrics.model_validate(data["metrics"])
        assert metrics.search_mode == "lexical"
        assert metrics.dense_retrieval_ms == 0.0
        assert metrics.rerank_ms == 0.0
        assert metrics.prompt_tokens == 45
        assert metrics.completion_tokens == 9
        assert metrics.total_tokens == 54
        assert metrics.query_type == "factual"
        assert metrics.planner_mode == "heuristic"
        assert metrics.sub_queries == ["How tall is Olympus Mons?"]
        assert metrics.planning_ms >= 0.0
        assert metrics.candidates_retrieved >= metrics.reranked_count >= 1
        assert metrics.neighbor_expanded_count >= 0
        assert metrics.chunk_zero_injected is False
        assert metrics.invalid_citations_stripped == 0

        conv_detail = (await async_client.get(f"/conversations/{conv_id}")).json()
        assert conv_detail["messages"][1]["metrics"] == data["metrics"]

    def test_build_rag_metrics_sanitizes_nan_inf_and_negative_values(self) -> None:
        rag_metrics = RAGService._build_rag_metrics(
            retrieval_metrics={
                "dense_retrieval_ms": float("nan"),
                "lexical_retrieval_ms": -4.5,
                "rerank_ms": float("inf"),
                "total_retrieval_ms": -1.0,
                "planning_ms": float("nan"),
                "candidates_retrieved": -3,
                "reranked_count": -1,
                "neighbor_expanded_count": -2,
                "search_mode": "hybrid",
            },
            chunks_retrieved=2,
            search_mode="hybrid",
            ttft_ms=float("nan"),
            llm_generation_ms=1e-12,
            total_duration_ms=float("inf"),
            prompt_tokens=-5,
            completion_tokens=10,
            invalid_citations_stripped=-4,
        )
        dumped = rag_metrics.model_dump(mode="json")
        serialized = json.dumps(dumped, allow_nan=False)
        assert serialized
        assert dumped["dense_retrieval_ms"] == 0.0
        assert dumped["lexical_retrieval_ms"] == 0.0
        assert dumped["rerank_ms"] == 0.0
        assert dumped["total_retrieval_ms"] == 0.0
        assert dumped["planning_ms"] == 0.0
        assert dumped["ttft_ms"] == 0.0
        assert dumped["total_duration_ms"] == 0.0
        assert dumped["prompt_tokens"] == 0
        assert dumped["candidates_retrieved"] == 0
        assert dumped["reranked_count"] == 0
        assert dumped["neighbor_expanded_count"] == 0
        assert dumped["invalid_citations_stripped"] == 0
        assert dumped["tokens_per_second"] >= 0.0
