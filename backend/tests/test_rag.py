"""Tests for Workspace RAG pipeline with source attribution (Milestone 7)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient

from app.chat_service import ChatService
from app.config import Settings
from app.exceptions import LLMProviderError
from app.main import app
from app.routers.rag import get_rag_service
from app.schemas.chat import ChatCompletionResponse, UsageInfo
from app.schemas.rag import RAGQueryRequest
from app.services.rag_service import RAGService
from app.services.vector_search_service import SearchResult, VectorSearchService

pytestmark = pytest.mark.anyio


# ---------------------------------------------------------------------------
# Unit tests for RAGService prompt construction
# ---------------------------------------------------------------------------


class TestRAGPromptBuilder:
    """Unit tests for RAGService.build_grounded_prompt."""

    def test_build_grounded_prompt_empty_chunks(self) -> None:
        service = RAGService()
        messages = service.build_grounded_prompt(
            question="What is the capital of Mars?",
            retrieved_chunks=[],
        )
        assert len(messages) == 2
        assert messages[0].role == "system"
        assert "No relevant documents or information were found" in messages[0].content
        assert "decline to speculate" in messages[0].content
        assert messages[1].role == "user"
        assert messages[1].content == "What is the capital of Mars?"

    def test_build_grounded_prompt_with_retrieved_chunks(self) -> None:
        service = RAGService()
        dummy_chunks = [
            SearchResult(
                chunk_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                document_name="mars_guide.pdf",
                content="Mars is the fourth planet from the Sun and the second-smallest planet.",
                similarity_score=0.92,
                chunk_index=0,
                metadata_json={"source": "nasa"},
            ),
            SearchResult(
                chunk_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                document_name="mars_guide.pdf",
                content="Olympus Mons is the largest volcano in the Solar System.",
                similarity_score=0.88,
                chunk_index=1,
            ),
        ]

        messages = service.build_grounded_prompt(
            question="Tell me about Mars volcanos",
            retrieved_chunks=dummy_chunks,
        )

        assert len(messages) == 2
        sys_content = messages[0].content
        assert messages[0].role == "system"
        assert "[Source 1]" in sys_content
        assert "mars_guide.pdf" in sys_content
        assert "Olympus Mons" in sys_content
        assert "ONLY on the clear facts" in sys_content
        assert messages[1].role == "user"
        assert messages[1].content == "Tell me about Mars volcanos"


# ---------------------------------------------------------------------------
# Integration tests for POST /workspaces/{workspace_id}/rag
# ---------------------------------------------------------------------------


class TestRAGApiEndpoint:
    """Integration tests for POST /workspaces/{workspace_id}/rag endpoint."""

    @pytest.fixture
    def mock_chat_service(self) -> MagicMock:
        """Create a mock ChatService returning verifiable completions."""
        mock_svc = MagicMock(spec=ChatService)

        async def _side_effect(request):
            # Check if prompt indicates context was found or empty
            sys_message = request.messages[0].content
            if "No relevant documents or information were found" in sys_message:
                return ChatCompletionResponse(
                    message="I could not find any relevant information in the workspace documents to answer your question.",
                    model="mock-gpt-model",
                    usage=UsageInfo(prompt_tokens=25, completion_tokens=18, total_tokens=43),
                )
            return ChatCompletionResponse(
                message="According to [Source 1], Mars has Olympus Mons, the largest volcano in the Solar System.",
                model="mock-gpt-model",
                usage=UsageInfo(prompt_tokens=120, completion_tokens=22, total_tokens=142),
            )

        mock_svc.complete = AsyncMock(side_effect=_side_effect)
        return mock_svc

    @pytest.fixture(autouse=True)
    def override_rag_service(self, mock_chat_service: MagicMock):
        """Override get_rag_service dependency with mocked ChatService."""
        rag_svc = RAGService(chat_service=mock_chat_service)
        app.dependency_overrides[get_rag_service] = lambda: rag_svc
        yield rag_svc
        app.dependency_overrides.pop(get_rag_service, None)

    async def test_rag_end_to_end_success(self, async_client: AsyncClient) -> None:
        """Verify successful RAG query with retrieved chunks and verifiable citations."""
        # 1. Create workspace
        ws_res = await async_client.post("/workspaces", json={"name": "Astronomy Workspace"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        # 2. Upload document with astronomy content
        doc_content = (
            "Mars is the fourth planet from the Sun. "
            "Olympus Mons on Mars is the largest volcano and highest planetary mountain known in the Solar System. "
            "It is over two and a half times the height of Mount Everest."
        ).encode("utf-8")

        up_res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("mars_facts.txt", doc_content, "text/plain")},
        )
        assert up_res.status_code == 201

        # 3. Ask a question matching document content
        rag_payload = {
            "question": "What is the largest volcano on Mars?",
            "top_k": 3,
            "score_threshold": 0.0,
        }
        res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json=rag_payload,
        )
        assert res.status_code == 200
        data = res.json()

        assert data["context_found"] is True
        assert "Olympus Mons" in data["answer"]
        assert len(data["sources"]) >= 1

        first_source = data["sources"][0]
        assert first_source["document_name"] == "mars_facts.txt"
        assert "volcano" in first_source["content"].lower()
        assert first_source["similarity_score"] > 0.0
        assert first_source["chunk_index"] >= 0
        assert uuid.UUID(first_source["chunk_id"])
        assert uuid.UUID(first_source["document_id"])

        assert data["model"] == "mock-gpt-model"
        assert data["usage"]["total_tokens"] == 142

    async def test_rag_empty_workspace_no_context(self, async_client: AsyncClient) -> None:
        """Verify RAG query in an empty workspace returns context_found=False and empty sources."""
        ws_res = await async_client.post("/workspaces", json={"name": "Empty WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "What is quantum computing?"},
        )
        assert res.status_code == 200
        data = res.json()

        assert data["context_found"] is False
        assert data["sources"] == []
        assert "could not find any relevant information" in data["answer"]
        assert data["usage"]["total_tokens"] == 43

    async def test_rag_score_threshold_filters_all_chunks(self, async_client: AsyncClient) -> None:
        """Verify that a high score_threshold excludes chunks and sets context_found=False."""
        ws_res = await async_client.post("/workspaces", json={"name": "Threshold WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        doc_content = "Some basic notes about gardening and plants.".encode("utf-8")
        await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("gardening.txt", doc_content, "text/plain")},
        )

        res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={
                "question": "Nuclear physics equations",
                "score_threshold": 0.9999,  # Impossibly high threshold for non-exact match
            },
        )
        assert res.status_code == 200
        data = res.json()

        assert data["context_found"] is False
        assert data["sources"] == []

    async def test_rag_workspace_isolation(self, async_client: AsyncClient) -> None:
        """Verify that chunks from Workspace A are never retrieved or cited in Workspace B."""
        # Create Workspace A and upload confidential doc
        ws_a = (await async_client.post("/workspaces", json={"name": "Workspace A"})).json()
        doc_a = "Secret project Orion is a classified aerospace propulsion initiative.".encode("utf-8")
        await async_client.post(
            f"/workspaces/{ws_a['id']}/documents/upload",
            files={"file": ("classified_orion.txt", doc_a, "text/plain")},
        )

        # Create Workspace B and upload culinary doc
        ws_b = (await async_client.post("/workspaces", json={"name": "Workspace B"})).json()
        doc_b = "Italian pasta recipes require semolina flour, eggs, and olive oil.".encode("utf-8")
        await async_client.post(
            f"/workspaces/{ws_b['id']}/documents/upload",
            files={"file": ("pasta_recipes.txt", doc_b, "text/plain")},
        )

        # Query Workspace B about Project Orion
        res_b = await async_client.post(
            f"/workspaces/{ws_b['id']}/rag",
            json={"question": "What is project Orion?"},
        )
        assert res_b.status_code == 200
        data_b = res_b.json()

        # All sources returned must strictly belong to Workspace B
        for source in data_b["sources"]:
            assert source["document_name"] != "classified_orion.txt"
            assert "classified" not in source["content"].lower()

    async def test_rag_workspace_not_found_returns_404(self, async_client: AsyncClient) -> None:
        """Verify 404 is returned when querying a nonexistent workspace UUID."""
        random_id = uuid.uuid4()
        res = await async_client.post(
            f"/workspaces/{random_id}/rag",
            json={"question": "Where is my document?"},
        )
        assert res.status_code == 404
        assert f"Workspace '{random_id}' not found." in res.json()["detail"]

    async def test_rag_invalid_request_validation(self, async_client: AsyncClient) -> None:
        """Verify 422 Unprocessable Entity for invalid request payloads."""
        ws_res = await async_client.post("/workspaces", json={"name": "Validation WS"})
        workspace_id = ws_res.json()["id"]

        # Empty question
        res_empty = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": ""},
        )
        assert res_empty.status_code == 422

        # Invalid top_k (le=20)
        res_top_k = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "Hello?", "top_k": 50},
        )
        assert res_top_k.status_code == 422

        # Invalid score_threshold (> 1.0)
        res_thresh = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "Hello?", "score_threshold": 1.5},
        )
        assert res_thresh.status_code == 422

        # Invalid search_mode
        res_mode = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "Hello?", "search_mode": "invalid_mode"},
        )
        assert res_mode.status_code == 422

    async def test_rag_search_modes_and_citation_metadata(
        self, async_client: AsyncClient
    ) -> None:
        """Verify RAG endpoint supports hybrid, semantic, and lexical modes with citation metadata."""
        ws_res = await async_client.post("/workspaces", json={"name": "RAG Modes WS"})
        workspace_id = ws_res.json()["id"]

        doc_content = (
            "Olympus Mons on Mars is the tallest planetary volcano in the Solar System."
        ).encode("utf-8")
        await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("mars_modes.txt", doc_content, "text/plain")},
        )

        # Hybrid mode
        hybrid_res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "tallest volcano on Mars", "search_mode": "hybrid"},
        )
        assert hybrid_res.status_code == 200
        hybrid_source = hybrid_res.json()["sources"][0]
        assert hybrid_source["match_type"] == "hybrid"
        assert hybrid_source["combined_score"] > 0.0
        assert hybrid_source["dense_rank"] == 1
        assert hybrid_source["lexical_rank"] == 1

        # Semantic mode
        sem_res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "tallest volcano on Mars", "search_mode": "semantic"},
        )
        assert sem_res.status_code == 200
        sem_source = sem_res.json()["sources"][0]
        assert sem_source["match_type"] == "semantic"
        assert sem_source["dense_rank"] == 1
        assert sem_source["lexical_rank"] is None

        # Lexical mode
        lex_res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "Olympus", "search_mode": "lexical"},
        )
        assert lex_res.status_code == 200
        lex_source = lex_res.json()["sources"][0]
        assert lex_source["match_type"] == "lexical"
        assert lex_source["lexical_rank"] == 1
        assert lex_source["dense_rank"] is None

    async def test_rag_defaults_to_configured_search_mode_when_omitted(
        self,
        async_client: AsyncClient,
        mock_chat_service: MagicMock,
    ) -> None:
        """When search_mode is omitted in the request, Settings.hybrid_search_default_mode applies."""
        custom_settings = Settings(_env_file=None, hybrid_search_default_mode="lexical")  # type: ignore[call-arg]
        custom_rag = RAGService(chat_service=mock_chat_service, settings=custom_settings)
        app.dependency_overrides[get_rag_service] = lambda: custom_rag

        ws_res = await async_client.post("/workspaces", json={"name": "Default Mode WS"})
        workspace_id = ws_res.json()["id"]
        await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("doc.txt", b"Unique lexical token OLYMPUS_MONS_99.", "text/plain")},
        )

        res = await async_client.post(
            f"/workspaces/{workspace_id}/rag",
            json={"question": "OLYMPUS_MONS_99"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["context_found"] is True
        assert data["sources"][0]["match_type"] == "lexical"


# ---------------------------------------------------------------------------
# Integration tests for POST /workspaces/{workspace_id}/rag/stream (Milestone 8)
# ---------------------------------------------------------------------------


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw SSE text payload into ordered (event_name, json_data) tuples."""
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
        assert event_name, f"Missing event name in SSE block: {block!r}"
        assert data_lines, f"Missing data payload in SSE block: {block!r}"
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class TestRAGStreamingEndpoint:
    """Integration and unit tests for POST /workspaces/{workspace_id}/rag/stream."""

    @pytest.fixture
    def mock_streaming_chat_service(self) -> MagicMock:
        """Create a mock ChatService supporting async token streaming."""
        mock_svc = MagicMock(spec=ChatService)

        async def _stream_side_effect(request) -> AsyncGenerator[str, None]:
            sys_message = request.messages[0].content
            if "No relevant documents or information were found" in sys_message:
                for tok in ["No ", "relevant ", "information ", "found."]:
                    yield tok
            else:
                for tok in ["According to ", "[Source 1], ", "Mars has ", "Olympus Mons."]:
                    yield tok

        mock_svc.stream = MagicMock(side_effect=_stream_side_effect)
        return mock_svc

    @pytest.fixture(autouse=True)
    def override_rag_service(self, mock_streaming_chat_service: MagicMock):
        """Override get_rag_service dependency with streaming-mocked ChatService."""
        rag_svc = RAGService(chat_service=mock_streaming_chat_service)
        app.dependency_overrides[get_rag_service] = lambda: rag_svc
        yield rag_svc
        app.dependency_overrides.pop(get_rag_service, None)

    async def test_rag_stream_end_to_end_success(self, async_client: AsyncClient) -> None:
        """Verify SSE headers, content-type, and sources -> token -> done sequence."""
        ws_res = await async_client.post("/workspaces", json={"name": "Streaming Mars WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        doc_content = (
            "Olympus Mons on Mars is the tallest volcano in the Solar System."
        ).encode("utf-8")
        up_res = await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={"file": ("mars_stream.txt", doc_content, "text/plain")},
        )
        assert up_res.status_code == 201

        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "What is the tallest volcano on Mars?", "top_k": 3},
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert response.headers.get("cache-control") == "no-cache"
            assert response.headers.get("x-accel-buffering") == "no"
            raw_body = (await response.aread()).decode("utf-8")

        events = _parse_sse_events(raw_body)
        assert len(events) >= 4
        assert events[0][0] == "sources"
        assert events[-2][0] == "metrics"
        assert events[-1] == ("done", {"finish_reason": "stop"})

        sources = events[0][1]["sources"]
        assert len(sources) >= 1
        assert sources[0]["document_name"] == "mars_stream.txt"
        assert "Olympus Mons" in sources[0]["content"]
        assert uuid.UUID(sources[0]["chunk_id"])
        assert uuid.UUID(sources[0]["document_id"])

        token_events = events[1:-2]
        assert all(name == "token" for name, _ in token_events)
        combined_answer = "".join(payload["token"] for _, payload in token_events)
        assert combined_answer == "According to [Source 1], Mars has Olympus Mons."

    async def test_rag_stream_empty_workspace_emits_empty_sources(
        self, async_client: AsyncClient
    ) -> None:
        """Verify empty workspace stream emits sources=[] then tokens and done."""
        ws_res = await async_client.post("/workspaces", json={"name": "Empty Stream WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "What is dark matter?"},
        ) as response:
            assert response.status_code == 200
            raw_body = (await response.aread()).decode("utf-8")

        events = _parse_sse_events(raw_body)
        assert events[0] == ("sources", {"sources": []})
        assert events[-1] == ("done", {"finish_reason": "stop"})
        answer = "".join(p["token"] for name, p in events if name == "token")
        assert answer == "No relevant information found."

    async def test_rag_stream_mid_generation_error_emits_error_event(
        self,
        async_client: AsyncClient,
        mock_streaming_chat_service: MagicMock,
    ) -> None:
        """Verify mid-stream LLM exception emits an SSE error event without crashing."""

        async def _failing_stream(request) -> AsyncGenerator[str, None]:
            yield "Partial "
            raise LLMProviderError("Upstream stream failed")

        mock_streaming_chat_service.stream = MagicMock(side_effect=_failing_stream)

        ws_res = await async_client.post("/workspaces", json={"name": "Failing Stream WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "Trigger mid-stream error"},
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            raw_body = (await response.aread()).decode("utf-8")

        events = _parse_sse_events(raw_body)
        assert [name for name, _ in events] == ["sources", "token", "error"]
        assert events[1][1] == {"token": "Partial "}
        assert events[2][1] == {"error": "Upstream stream failed"}

    async def test_rag_stream_nonexistent_workspace_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        """Verify nonexistent workspace returns HTTP 404 before starting SSE stream."""
        random_id = uuid.uuid4()
        res = await async_client.post(
            f"/workspaces/{random_id}/rag/stream",
            json={"question": "Hello?"},
        )
        assert res.status_code == 404
        assert f"Workspace '{random_id}' not found." in res.json()["detail"]

    async def test_rag_stream_invalid_request_returns_422(
        self, async_client: AsyncClient
    ) -> None:
        """Verify invalid request parameters return HTTP 422."""
        ws_res = await async_client.post("/workspaces", json={"name": "Stream Validation WS"})
        workspace_id = ws_res.json()["id"]

        res = await async_client.post(
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": ""},
        )
        assert res.status_code == 422

    async def test_rag_service_answer_question_stream_direct(
        self,
        db_session,
        override_rag_service: RAGService,
    ) -> None:
        """Verify RAGService.answer_question_stream yields ordered SSE frames."""
        from app.models.workspace import Workspace

        ws = Workspace(name="Direct Stream WS")
        db_session.add(ws)
        await db_session.commit()
        await db_session.refresh(ws)

        frames = [
            frame
            async for frame in override_rag_service.answer_question_stream(
                session=db_session,
                workspace_id=ws.id,
                request=RAGQueryRequest(question="Direct check"),
            )
        ]

        events = _parse_sse_events("".join(frames))
        assert events[0][0] == "sources"
        assert events[-1] == ("done", {"finish_reason": "stop"})

    async def test_rag_stream_forwards_search_mode_and_validates_invalid_mode(
        self, async_client: AsyncClient
    ) -> None:
        """Verify SSE stream emits match_type/combined_score metadata and rejects invalid search_mode."""
        ws_res = await async_client.post("/workspaces", json={"name": "Stream Search Mode WS"})
        workspace_id = ws_res.json()["id"]

        await async_client.post(
            f"/workspaces/{workspace_id}/documents/upload",
            files={
                "file": (
                    "mars_modes_stream.txt",
                    b"Olympus Mons volcano reaches 22 km height on Mars.",
                    "text/plain",
                )
            },
        )

        # Invalid search_mode returns 422
        invalid_res = await async_client.post(
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "Olympus Mons", "search_mode": "unsupported"},
        )
        assert invalid_res.status_code == 422

        # Hybrid stream
        async with async_client.stream(
            "POST",
            f"/workspaces/{workspace_id}/rag/stream",
            json={"question": "Olympus Mons volcano", "search_mode": "hybrid"},
        ) as response:
            assert response.status_code == 200
            raw_body = (await response.aread()).decode("utf-8")

        events = _parse_sse_events(raw_body)
        assert events[0][0] == "sources"
        streamed_source = events[0][1]["sources"][0]
        assert streamed_source["match_type"] == "hybrid"
        assert streamed_source["combined_score"] > 0.0
        assert 0.0 < streamed_source["similarity_score"] <= 1.0


from types import SimpleNamespace as _RAGSimpleNamespace
from unittest.mock import AsyncMock as _RAGAsyncMock

from app.config import Settings as _RAGSettings
from app.models.document import Document as _DocumentModel
from app.models.document_chunk import DocumentChunk as _DocumentChunkModel
from app.models.workspace import Workspace as _WorkspaceModel
from app.services.query_planner_service import QueryPlan as _QueryPlan
from app.services.rag_service import validate_and_sanitize_citations as _validate_citations
from app.services.vector_search_service import SearchResult as _SearchResult


class TestOPRAGPipelineFeatures:
    """Tests for OP RAG Chunk #0 injection, neighbor expansion, token packing, and citation validation."""

    def test_validate_and_sanitize_citations_strips_out_of_range_and_preserves_valid(
        self,
    ) -> None:
        raw = (
            "Mars has volcanoes [Source 1] and ice caps [Source 99]. "
            "See [Fuente 0] plus corroboration in [Source 2, 12]."
        )
        cleaned, stripped = _validate_citations(raw, max_source_index=2)

        assert stripped == 3
        assert "[Source 1]" in cleaned
        assert "[Source 2]" in cleaned
        assert "[Source 99]" not in cleaned
        assert "[Fuente 0]" not in cleaned
        assert "12" not in cleaned

    async def test_inject_ficha_chunks_prepends_chunk_zero_without_evicting_body(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = _WorkspaceModel(name="Ficha Injection WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = _DocumentModel(
            workspace_id=ws.id,
            filename="handbook.pdf",
            file_type="pdf",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        c0 = _DocumentChunkModel(
            document_id=doc.id,
            chunk_index=0,
            content="Ficha del documento: Author: Elena Vance. Chapters: 1 Intro, 2 Governance.",
            char_count=75,
            token_count=15,
            metadata_json={"chunk_type": "document_ficha", "title": "Handbook"},
        )
        c1 = _DocumentChunkModel(
            document_id=doc.id,
            chunk_index=1,
            content="Body chunk one about governance rules.",
            char_count=38,
            token_count=7,
            metadata_json={"section_heading": "1 Intro"},
        )
        c2 = _DocumentChunkModel(
            document_id=doc.id,
            chunk_index=2,
            content="Body chunk two about auditing processes.",
            char_count=40,
            token_count=7,
            metadata_json={"section_heading": "2 Governance"},
        )
        db_session.add_all([c0, c1, c2])
        await db_session.commit()

        rag = RAGService()
        body_results = [
            _SearchResult(
                chunk_id=c1.id,
                document_id=doc.id,
                document_name="handbook.pdf",
                content=c1.content,
                similarity_score=0.82,
                chunk_index=1,
                metadata_json=c1.metadata_json,
            ),
            _SearchResult(
                chunk_id=c2.id,
                document_id=doc.id,
                document_name="handbook.pdf",
                content=c2.content,
                similarity_score=0.79,
                chunk_index=2,
                metadata_json=c2.metadata_json,
            ),
        ]
        plan = _QueryPlan(
            original_question="¿Quién es la autora?",
            rewritten_query="¿Quién es la autora?",
            query_type="metadata_or_structure",
            sub_queries=["¿Quién es la autora?"],
            include_ficha=True,
        )

        updated, injected = await rag._inject_ficha_chunks(
            session=db_session,
            workspace_id=ws.id,
            retrieved_chunks=body_results,
            plan=plan,
        )

        assert injected is True
        assert [item.chunk_index for item in updated] == [0, 1, 2]
        assert updated[0].metadata_json is not None
        assert updated[0].metadata_json["injected_as_ficha"] is True

    async def test_expand_neighbor_windows_stitches_overlap_respects_headings_and_skips_chunk_zero(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = _WorkspaceModel(name="Neighbor Expand WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = _DocumentModel(
            workspace_id=ws.id,
            filename="manual.pdf",
            file_type="pdf",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        overlap_seam = "Shared overlap seam between chunks"
        chunks = [
            _DocumentChunkModel(
                document_id=doc.id,
                chunk_index=0,
                content="Document Sheet Ficha should never merge into Chapter 1.",
                char_count=55,
                token_count=10,
                metadata_json={"chunk_type": "document_ficha", "section_heading": "Document Sheet"},
            ),
            _DocumentChunkModel(
                document_id=doc.id,
                chunk_index=1,
                content=f"Chapter 1 beginning text. {overlap_seam}",
                char_count=60,
                token_count=10,
                metadata_json={"section_heading": "Chapter 1"},
            ),
            _DocumentChunkModel(
                document_id=doc.id,
                chunk_index=2,
                content=f"{overlap_seam} continues cleanly in the middle.",
                char_count=70,
                token_count=11,
                metadata_json={"section_heading": "Chapter 1"},
            ),
            _DocumentChunkModel(
                document_id=doc.id,
                chunk_index=3,
                content="Chapter 1 ending sentence.",
                char_count=26,
                token_count=5,
                metadata_json={"section_heading": "Chapter 1"},
            ),
            _DocumentChunkModel(
                document_id=doc.id,
                chunk_index=4,
                content="Chapter 2 unrelated heading content.",
                char_count=36,
                token_count=6,
                metadata_json={"section_heading": "Chapter 2"},
            ),
        ]
        db_session.add_all(chunks)
        await db_session.commit()

        rag = RAGService(settings=_RAGSettings(rag_neighbor_expand_top_n=4))

        # Expanding chunk #2 merges #1 and #3, deduplicating overlap_seam cleanly
        anchor_mid = _SearchResult(
            chunk_id=chunks[2].id,
            document_id=doc.id,
            document_name="manual.pdf",
            content=chunks[2].content,
            similarity_score=0.90,
            chunk_index=2,
            metadata_json=chunks[2].metadata_json,
        )
        results_mid, expanded_mid, count_mid = await rag._expand_neighbor_windows(
            session=db_session, retrieved_chunks=[anchor_mid]
        )
        assert count_mid == 2
        stitched_text = expanded_mid[chunks[2].id]
        assert stitched_text.count(overlap_seam) == 1
        assert "Chapter 1 beginning text." in stitched_text
        assert "Chapter 1 ending sentence." in stitched_text
        assert results_mid[0].metadata_json["neighbor_expanded"] is True
        assert results_mid[0].metadata_json["expanded_chunk_range"] == [1, 3]

        # Expanding boundary chunks #1 and #3 must NOT merge Chunk #0 or cross into Chapter 2 (#4)
        anchor_left = _SearchResult(
            chunk_id=chunks[1].id,
            document_id=doc.id,
            document_name="manual.pdf",
            content=chunks[1].content,
            similarity_score=0.88,
            chunk_index=1,
            metadata_json=chunks[1].metadata_json,
        )
        anchor_right = _SearchResult(
            chunk_id=chunks[3].id,
            document_id=doc.id,
            document_name="manual.pdf",
            content=chunks[3].content,
            similarity_score=0.85,
            chunk_index=3,
            metadata_json=chunks[3].metadata_json,
        )
        _, expanded_edges, _ = await rag._expand_neighbor_windows(
            session=db_session, retrieved_chunks=[anchor_left, anchor_right]
        )
        assert "Document Sheet Ficha" not in expanded_edges[chunks[1].id]
        assert "Chapter 2 unrelated" not in expanded_edges[chunks[3].id]

    def test_pack_context_blocks_enforces_budget_and_prioritizes_ficha(self) -> None:
        rag = RAGService(settings=_RAGSettings(rag_max_context_tokens=260))
        doc_id = uuid.uuid4()
        c_ficha = _SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            document_name="guide.pdf",
            content="Ficha: Author Dr. Vance.",
            similarity_score=1.0,
            chunk_index=0,
            metadata_json={"injected_as_ficha": True, "title": "Guide"},
        )
        c_body1 = _SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            document_name="guide.pdf",
            content="Anchor body one facts.",
            similarity_score=0.90,
            chunk_index=1,
        )
        c_body2 = _SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            document_name="guide.pdf",
            content="Oversized body two " + ("word " * 400),
            similarity_score=0.70,
            chunk_index=2,
        )
        expanded = {c_body1.chunk_id: "Expanded huge context " + ("filler " * 400)}

        packed = rag._pack_context_blocks([c_ficha, c_body1, c_body2], expanded_texts=expanded)
        assert "Ficha: Author Dr. Vance." in packed
        # c_body1 falls back cleanly to concise anchor instead of blowing the 260-token budget
        assert "Anchor body one facts." in packed
        assert "Oversized body two" not in packed

    async def test_answer_question_injects_ficha_and_strips_invalid_citations(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        ws = _WorkspaceModel(name="OP RAG EndToEnd WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = _DocumentModel(
            workspace_id=ws.id,
            filename="report.pdf",
            file_type="pdf",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        c0 = _DocumentChunkModel(
            document_id=doc.id,
            chunk_index=0,
            content="Ficha del documento: Title: Annual Report. Author: Elena Vance.",
            char_count=63,
            token_count=12,
            metadata_json={"chunk_type": "document_ficha", "title": "Annual Report"},
        )
        c1 = _DocumentChunkModel(
            document_id=doc.id,
            chunk_index=1,
            content="Budget surplus reached 12 million.",
            char_count=34,
            token_count=6,
            metadata_json={"section_heading": "Finance"},
        )
        db_session.add_all([c0, c1])
        await db_session.commit()

        from app.schemas.chat import UsageInfo as _RAGUsageInfo

        mock_chat = _RAGAsyncMock()
        mock_chat.complete.return_value = _RAGSimpleNamespace(
            message="The author is Elena Vance [Source 1]. Phantom note [Source 99].",
            model="gpt-4o-mini",
            usage=_RAGUsageInfo(prompt_tokens=60, completion_tokens=14, total_tokens=74),
        )
        rag = RAGService(
            chat_service=mock_chat,
            settings=_RAGSettings(
                openai_api_key="mock-key",
                embedding_provider="mock",
                hybrid_search_default_mode="lexical",
            ),
        )

        res = await rag.answer_question(
            session=db_session,
            workspace_id=ws.id,
            request=RAGQueryRequest(question="¿Quién es el autor del reporte?", search_mode="lexical"),
        )

        assert "[Source 1]" in res.answer
        assert "[Source 99]" not in res.answer
        assert res.metrics is not None
        assert res.metrics.chunk_zero_injected is True
        assert res.metrics.query_type == "metadata_or_structure"
        assert res.metrics.invalid_citations_stripped == 1
        assert res.sources[0].chunk_index == 0
