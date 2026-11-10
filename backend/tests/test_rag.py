"""Tests for Workspace RAG pipeline with source attribution (Milestone 7)."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient

from app.chat_service import ChatService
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
