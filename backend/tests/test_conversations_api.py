"""Integration tests for the Conversations REST API router."""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.services import conversation_service

pytestmark = pytest.mark.anyio


class TestConversationsAPI:
    """End-to-end API contract tests for /conversations endpoints."""

    async def test_create_list_get_patch_delete_conversation_lifecycle(
        self, async_client: AsyncClient
    ) -> None:
        # 1. Create workspace and conversations
        ws_res = await async_client.post("/workspaces", json={"name": "API Thread WS"})
        assert ws_res.status_code == 201
        workspace_id = ws_res.json()["id"]

        create_default = await async_client.post("/conversations", json={})
        assert create_default.status_code == 201
        conv_default = create_default.json()
        assert conv_default["title"] == "New Conversation"
        assert conv_default["workspace_id"] is None
        assert uuid.UUID(conv_default["id"])

        create_scoped = await async_client.post(
            "/conversations",
            json={"title": "Mars Exploration", "workspace_id": workspace_id},
        )
        assert create_scoped.status_code == 201
        conv_scoped = create_scoped.json()
        assert conv_scoped["title"] == "Mars Exploration"
        assert conv_scoped["workspace_id"] == workspace_id

        # 2. List all conversations & filter by workspace_id
        list_all = await async_client.get("/conversations")
        assert list_all.status_code == 200
        assert len(list_all.json()) == 2

        list_filtered = await async_client.get(
            "/conversations", params={"workspace_id": workspace_id}
        )
        assert list_filtered.status_code == 200
        filtered_items = list_filtered.json()
        assert len(filtered_items) == 1
        assert filtered_items[0]["id"] == conv_scoped["id"]

        # 3. Get detail
        detail_res = await async_client.get(f"/conversations/{conv_scoped['id']}")
        assert detail_res.status_code == 200
        detail_data = detail_res.json()
        assert detail_data["id"] == conv_scoped["id"]
        assert detail_data["messages"] == []

        # 4. Patch title
        patch_res = await async_client.patch(
            f"/conversations/{conv_scoped['id']}",
            json={"title": "Renamed Mars Thread"},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["title"] == "Renamed Mars Thread"

        # 5. Delete conversation (204) and confirm 404 thereafter
        del_res = await async_client.delete(f"/conversations/{conv_scoped['id']}")
        assert del_res.status_code == 204

        get_deleted = await async_client.get(f"/conversations/{conv_scoped['id']}")
        assert get_deleted.status_code == 404

    async def test_get_conversation_messages_returns_ordered_citations(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        create_res = await async_client.post(
            "/conversations", json={"title": "Citation Thread"}
        )
        assert create_res.status_code == 201
        conv_id = uuid.UUID(create_res.json()["id"])

        citations = [
            {
                "chunk_id": str(uuid.uuid4()),
                "document_id": str(uuid.uuid4()),
                "document_name": "physics.pdf",
                "chunk_index": 2,
                "content": "Energy equals mass times speed of light squared.",
                "similarity_score": 0.95,
            }
        ]
        await conversation_service.save_message(
            db_session, conv_id, role="user", content="What is E=mc^2?"
        )
        await conversation_service.save_message(
            db_session,
            conv_id,
            role="assistant",
            content="According to [Source 1], it relates energy and mass.",
            citations=citations,
        )
        await db_session.commit()

        msgs_res = await async_client.get(f"/conversations/{conv_id}/messages")
        assert msgs_res.status_code == 200
        msgs = msgs_res.json()
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["citations"] is None
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["citations"] == citations

        detail_res = await async_client.get(f"/conversations/{conv_id}")
        assert detail_res.status_code == 200
        assert len(detail_res.json()["messages"]) == 2

    async def test_not_found_and_validation_errors(
        self, async_client: AsyncClient
    ) -> None:
        missing_id = uuid.uuid4()

        assert (await async_client.get(f"/conversations/{missing_id}")).status_code == 404
        assert (
            await async_client.patch(
                f"/conversations/{missing_id}", json={"title": "Nope"}
            )
        ).status_code == 404
        assert (
            await async_client.delete(f"/conversations/{missing_id}")
        ).status_code == 404
        assert (
            await async_client.get(f"/conversations/{missing_id}/messages")
        ).status_code == 404
        assert (
            await async_client.post(
                "/conversations", json={"workspace_id": str(missing_id)}
            )
        ).status_code == 404

        created = (await async_client.post("/conversations", json={})).json()
        bad_patch = await async_client.patch(
            f"/conversations/{created['id']}", json={"title": ""}
        )
        assert bad_patch.status_code == 422
