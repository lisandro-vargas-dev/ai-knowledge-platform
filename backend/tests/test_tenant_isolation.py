"""Integration tests verifying strict multi-tenant workspace and conversation isolation."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat_service import ChatService
from app.config import get_settings
from app.core.security import hash_password
from app.main import app
from app.models.conversation import Conversation
from app.models.user import User
from app.models.workspace import Workspace
from app.routers.rag import get_rag_service
from app.schemas.chat import ChatCompletionResponse, UsageInfo
from app.services.auth_service import create_user_token
from app.services.rag_service import RAGService

pytestmark = pytest.mark.anyio


async def _register_and_login(
    client: AsyncClient, email: str, password: str = "TenantPass123!"
) -> dict[str, str]:
    """Register a user and return Authorization headers for subsequent requests."""
    reg = await client.post(
        "/auth/register",
        json={"email": email, "password": password},
    )
    assert reg.status_code == 201
    login = await client.post(
        "/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


class TestMultiTenantIsolation:
    """Ensure users cannot list, read, modify, delete, search, or query other tenants' data."""

    @pytest.fixture(autouse=True)
    def override_rag(self):
        mock_chat = MagicMock(spec=ChatService)
        mock_chat.complete = AsyncMock(
            return_value=ChatCompletionResponse(
                message="Grounded answer [Source 1].",
                model="mock-gpt",
                usage=UsageInfo(prompt_tokens=20, completion_tokens=8, total_tokens=28),
            )
        )

        async def _stream(_request: Any) -> AsyncGenerator[str, None]:
            yield "Grounded stream."

        mock_chat.stream = MagicMock(side_effect=_stream)
        rag_svc = RAGService(chat_service=mock_chat)
        app.dependency_overrides[get_rag_service] = lambda: rag_svc
        yield rag_svc
        app.dependency_overrides.pop(get_rag_service, None)

    async def test_user_cannot_access_or_query_another_users_workspace_documents_or_rag(
        self, raw_async_client: AsyncClient
    ) -> None:
        headers_a = await _register_and_login(raw_async_client, "tenant-a@example.com")
        headers_b = await _register_and_login(raw_async_client, "tenant-b@example.com")

        # User A creates Workspace A and uploads a confidential document
        ws_a_res = await raw_async_client.post(
            "/workspaces",
            json={"name": "Alpha Secret Workspace"},
            headers=headers_a,
        )
        assert ws_a_res.status_code == 201
        ws_a_id = ws_a_res.json()["id"]

        up_res = await raw_async_client.post(
            f"/workspaces/{ws_a_id}/documents/upload",
            files={"file": ("secret.txt", b"Project Phoenix launch codes.", "text/plain")},
            headers=headers_a,
        )
        assert up_res.status_code == 201
        doc_a_id = up_res.json()["id"]

        # User B creates Workspace B
        ws_b_res = await raw_async_client.post(
            "/workspaces",
            json={"name": "Beta Workspace"},
            headers=headers_b,
        )
        assert ws_b_res.status_code == 201
        ws_b_id = ws_b_res.json()["id"]

        # Workspace list is strictly scoped to each tenant
        list_a = await raw_async_client.get("/workspaces", headers=headers_a)
        assert list_a.status_code == 200
        assert [w["id"] for w in list_a.json()["items"]] == [ws_a_id]

        list_b = await raw_async_client.get("/workspaces", headers=headers_b)
        assert list_b.status_code == 200
        assert [w["id"] for w in list_b.json()["items"]] == [ws_b_id]

        # User B is blocked (403) from reading, updating, deleting, or querying Workspace A
        assert (
            await raw_async_client.get(f"/workspaces/{ws_a_id}", headers=headers_b)
        ).status_code == 403
        assert (
            await raw_async_client.patch(
                f"/workspaces/{ws_a_id}",
                json={"name": "Hijacked"},
                headers=headers_b,
            )
        ).status_code == 403
        assert (
            await raw_async_client.delete(f"/workspaces/{ws_a_id}", headers=headers_b)
        ).status_code == 403

        # User B is blocked (403) from all Document endpoints on Workspace A / Document A
        assert (
            await raw_async_client.get(
                f"/workspaces/{ws_a_id}/documents", headers=headers_b
            )
        ).status_code == 403
        assert (
            await raw_async_client.post(
                f"/workspaces/{ws_a_id}/documents/upload",
                files={"file": ("intruder.txt", b"Unauthorized upload", "text/plain")},
                headers=headers_b,
            )
        ).status_code == 403
        assert (
            await raw_async_client.get(
                f"/workspaces/{ws_a_id}/documents/{doc_a_id}", headers=headers_b
            )
        ).status_code == 403
        assert (
            await raw_async_client.get(
                f"/workspaces/{ws_a_id}/documents/{doc_a_id}/chunks", headers=headers_b
            )
        ).status_code == 403
        assert (
            await raw_async_client.get(
                f"/documents/{doc_a_id}/chunks", headers=headers_b
            )
        ).status_code == 403
        assert (
            await raw_async_client.delete(
                f"/workspaces/{ws_a_id}/documents/{doc_a_id}", headers=headers_b
            )
        ).status_code == 403

        # User B is blocked (403) from Search, RAG, and RAG SSE Streaming on Workspace A
        assert (
            await raw_async_client.post(
                f"/workspaces/{ws_a_id}/search",
                json={"query": "Project Phoenix"},
                headers=headers_b,
            )
        ).status_code == 403
        assert (
            await raw_async_client.post(
                f"/workspaces/{ws_a_id}/rag",
                json={"question": "What are the launch codes?"},
                headers=headers_b,
            )
        ).status_code == 403
        assert (
            await raw_async_client.post(
                f"/workspaces/{ws_a_id}/rag/stream",
                json={"question": "What are the launch codes?"},
                headers=headers_b,
            )
        ).status_code == 403

        # User A still has full access to Workspace A RAG & Search
        rag_a = await raw_async_client.post(
            f"/workspaces/{ws_a_id}/rag",
            json={"question": "What is Project Phoenix?"},
            headers=headers_a,
        )
        assert rag_a.status_code == 200
        assert rag_a.json()["context_found"] is True

    async def test_user_cannot_access_or_hijack_another_users_conversations(
        self, raw_async_client: AsyncClient
    ) -> None:
        headers_a = await _register_and_login(raw_async_client, "conv-a@example.com")
        headers_b = await _register_and_login(raw_async_client, "conv-b@example.com")

        ws_a = (
            await raw_async_client.post(
                "/workspaces", json={"name": "WS Conv A"}, headers=headers_a
            )
        ).json()
        ws_b = (
            await raw_async_client.post(
                "/workspaces", json={"name": "WS Conv B"}, headers=headers_b
            )
        ).json()

        # User A creates both a workspace-scoped conversation and a direct conversation
        conv_a_ws = (
            await raw_async_client.post(
                "/conversations",
                json={"title": "Scoped A", "workspace_id": ws_a["id"]},
                headers=headers_a,
            )
        ).json()
        conv_a_direct = (
            await raw_async_client.post(
                "/conversations",
                json={"title": "Direct A"},
                headers=headers_a,
            )
        ).json()

        # User B's listing excludes all of User A's conversations
        list_b = await raw_async_client.get("/conversations", headers=headers_b)
        assert list_b.status_code == 200
        assert list_b.json() == []

        # User B cannot create a conversation inside Workspace A
        assert (
            await raw_async_client.post(
                "/conversations",
                json={"title": "Intrude", "workspace_id": ws_a["id"]},
                headers=headers_b,
            )
        ).status_code == 403

        # User B cannot read, rename, delete, or fetch messages of User A's conversations
        for conv_id in (conv_a_ws["id"], conv_a_direct["id"]):
            assert (
                await raw_async_client.get(f"/conversations/{conv_id}", headers=headers_b)
            ).status_code == 403
            assert (
                await raw_async_client.patch(
                    f"/conversations/{conv_id}",
                    json={"title": "Tampered"},
                    headers=headers_b,
                )
            ).status_code == 403
            assert (
                await raw_async_client.delete(
                    f"/conversations/{conv_id}", headers=headers_b
                )
            ).status_code == 403
            assert (
                await raw_async_client.get(
                    f"/conversations/{conv_id}/messages", headers=headers_b
                )
            ).status_code == 403

            # User B cannot hijack User A's conversation in their own Workspace B RAG call
            assert (
                await raw_async_client.post(
                    f"/workspaces/{ws_b['id']}/rag",
                    json={"question": "Inject", "conversation_id": conv_id},
                    headers=headers_b,
                )
            ).status_code == 403
            assert (
                await raw_async_client.post(
                    f"/workspaces/{ws_b['id']}/rag/stream",
                    json={"question": "Inject", "conversation_id": conv_id},
                    headers=headers_b,
                )
            ).status_code == 403

    async def test_admin_and_legacy_unowned_workspace_access(
        self,
        raw_async_client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        headers_user = await _register_and_login(raw_async_client, "member@example.com")

        # User creates an owned workspace
        owned_ws = (
            await raw_async_client.post(
                "/workspaces",
                json={"name": "Member Owned WS"},
                headers=headers_user,
            )
        ).json()

        # Legacy unowned workspace & conversation (owner_id=None) are blocked by default
        legacy_ws = Workspace(name="Legacy Seeded WS", owner_id=None)
        legacy_conv = Conversation(title="Legacy Seeded Conv", owner_id=None)
        db_session.add_all([legacy_ws, legacy_conv])
        await db_session.commit()
        await db_session.refresh(legacy_ws)
        await db_session.refresh(legacy_conv)
        legacy_ws_id = legacy_ws.id
        legacy_conv_id = legacy_conv.id

        assert (
            await raw_async_client.get(
                f"/workspaces/{legacy_ws_id}", headers=headers_user
            )
        ).status_code == 403
        assert (
            await raw_async_client.get(
                f"/conversations/{legacy_conv_id}", headers=headers_user
            )
        ).status_code == 403

        member_list = await raw_async_client.get("/workspaces", headers=headers_user)
        assert member_list.status_code == 200
        assert [w["id"] for w in member_list.json()["items"]] == [owned_ws["id"]]

        # Opting into ALLOW_LEGACY_UNOWNED_ACCESS=true grants read-only access to non-admins
        monkeypatch.setenv("ALLOW_LEGACY_UNOWNED_ACCESS", "true")
        get_settings.cache_clear()
        legacy_get = await raw_async_client.get(
            f"/workspaces/{legacy_ws_id}", headers=headers_user
        )
        assert legacy_get.status_code == 200
        assert legacy_get.json()["name"] == "Legacy Seeded WS"
        assert (
            await raw_async_client.patch(
                f"/workspaces/{legacy_ws_id}",
                json={"name": "Hijack Legacy"},
                headers=headers_user,
            )
        ).status_code == 403
        assert (
            await raw_async_client.delete(
                f"/workspaces/{legacy_ws_id}", headers=headers_user
            )
        ).status_code == 403
        monkeypatch.setenv("ALLOW_LEGACY_UNOWNED_ACCESS", "false")
        get_settings.cache_clear()

        # Admin user can list and retrieve workspaces across tenants regardless of legacy flag
        admin = User(
            email="admin@example.com",
            hashed_password=hash_password("AdminPass123!"),
            role="admin",
            is_active=True,
        )
        db_session.add(admin)
        await db_session.commit()
        await db_session.refresh(admin)
        admin_headers = {"Authorization": f"Bearer {create_user_token(admin)}"}

        admin_list = await raw_async_client.get("/workspaces", headers=admin_headers)
        assert admin_list.status_code == 200
        ids = {item["id"] for item in admin_list.json()["items"]}
        assert owned_ws["id"] in ids
        assert str(legacy_ws_id) in ids

        admin_get = await raw_async_client.get(
            f"/workspaces/{owned_ws['id']}", headers=admin_headers
        )
        assert admin_get.status_code == 200
