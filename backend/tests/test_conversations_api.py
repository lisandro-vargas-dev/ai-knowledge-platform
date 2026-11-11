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

    async def test_historical_citations_remain_readable_after_document_and_workspace_deletion(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        ws_res = await async_client.post("/workspaces", json={"name": "Citations Integrity WS"})
        assert ws_res.status_code == 201
        ws_id = ws_res.json()["id"]

        up_res = await async_client.post(
            f"/workspaces/{ws_id}/documents/upload",
            files={"file": ("legacy_doc.txt", b"Historical chunk content.", "text/plain")},
        )
        assert up_res.status_code == 201
        doc_id = up_res.json()["id"]

        chunks_res = await async_client.get(f"/documents/{doc_id}/chunks")
        assert chunks_res.status_code == 200
        chunk_id = chunks_res.json()["chunks"][0]["id"]

        conv_res = await async_client.post(
            "/conversations",
            json={"title": "Legacy Cited Thread", "workspace_id": ws_id},
        )
        assert conv_res.status_code == 201
        conv_id = uuid.UUID(conv_res.json()["id"])

        citations = [
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "document_name": "legacy_doc.txt",
                "chunk_index": 0,
                "content": "Historical chunk content.",
                "similarity_score": 0.92,
            }
        ]
        await conversation_service.save_message(
            db_session, conv_id, role="user", content="Quote legacy doc"
        )
        await conversation_service.save_message(
            db_session,
            conv_id,
            role="assistant",
            content="Cited [Source 1].",
            citations=citations,
        )
        await db_session.commit()

        # Delete the cited document and verify conversation endpoints still return intact citations
        del_doc = await async_client.delete(f"/workspaces/{ws_id}/documents/{doc_id}")
        assert del_doc.status_code == 204

        conv_after_doc_del = await async_client.get(f"/conversations/{conv_id}")
        assert conv_after_doc_del.status_code == 200
        assert conv_after_doc_del.json()["messages"][1]["citations"] == citations

        msgs_after_doc_del = await async_client.get(f"/conversations/{conv_id}/messages")
        assert msgs_after_doc_del.status_code == 200
        assert msgs_after_doc_del.json()[1]["citations"] == citations

        # Delete parent workspace and verify conversation detaches cleanly with citations intact
        del_ws = await async_client.delete(f"/workspaces/{ws_id}")
        assert del_ws.status_code == 204

        conv_after_ws_del = await async_client.get(f"/conversations/{conv_id}")
        assert conv_after_ws_del.status_code == 200
        assert conv_after_ws_del.json()["workspace_id"] is None
        assert conv_after_ws_del.json()["messages"][1]["citations"] == citations

        msgs_after_ws_del = await async_client.get(f"/conversations/{conv_id}/messages")
        assert msgs_after_ws_del.status_code == 200
        assert msgs_after_ws_del.json()[1]["citations"] == citations
