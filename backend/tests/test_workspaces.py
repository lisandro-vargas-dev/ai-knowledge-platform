"""Integration tests for Workspace persistence and REST API endpoints."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
import pytest
from httpx import AsyncClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import get_settings
from app.core.security import hash_password
from app.db.base import Base
from app.models.conversation import ChatMessage, Conversation
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace

pytestmark = pytest.mark.anyio


class TestWorkspaceCreation:
    """Test POST /workspaces endpoint."""

    async def test_create_workspace_success(self, async_client: AsyncClient) -> None:
        payload = {
            "name": "Engineering Knowledge",
            "description": "Technical docs and RFCs",
        }
        response = await async_client.post("/workspaces", json=payload)
        assert response.status_code == 201

        data = response.json()
        assert "id" in data
        assert data["name"] == "Engineering Knowledge"
        assert data["description"] == "Technical docs and RFCs"
        assert "created_at" in data
        assert "updated_at" in data

    async def test_create_workspace_without_description(
        self, async_client: AsyncClient
    ) -> None:
        payload = {"name": "Minimal Workspace"}
        response = await async_client.post("/workspaces", json=payload)
        assert response.status_code == 201

        data = response.json()
        assert data["name"] == "Minimal Workspace"
        assert data["description"] is None

    async def test_create_workspace_validation_failure(
        self, async_client: AsyncClient
    ) -> None:
        # Empty name
        response = await async_client.post("/workspaces", json={"name": ""})
        assert response.status_code == 422

        # Missing name
        response = await async_client.post("/workspaces", json={})
        assert response.status_code == 422


class TestWorkspaceRetrieval:
    """Test GET /workspaces and GET /workspaces/{id} endpoints."""

    async def test_get_workspace_by_id(self, async_client: AsyncClient) -> None:
        create_res = await async_client.post(
            "/workspaces",
            json={"name": "Target Workspace", "description": "Specific lookup"},
        )
        assert create_res.status_code == 201
        workspace_id = create_res.json()["id"]

        get_res = await async_client.get(f"/workspaces/{workspace_id}")
        assert get_res.status_code == 200
        data = get_res.json()
        assert data["id"] == workspace_id
        assert data["name"] == "Target Workspace"
        assert data["description"] == "Specific lookup"

    async def test_get_nonexistent_workspace_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        random_id = str(uuid.uuid4())
        response = await async_client.get(f"/workspaces/{random_id}")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    async def test_list_workspaces_empty(self, async_client: AsyncClient) -> None:
        response = await async_client.get("/workspaces")
        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []
        assert data["total"] == 0
        assert data["limit"] == 50
        assert data["offset"] == 0

    async def test_list_workspaces_with_pagination(
        self, async_client: AsyncClient
    ) -> None:
        for i in range(5):
            await async_client.post(
                "/workspaces",
                json={"name": f"Workspace {i}"},
            )

        # First page, limit 2
        res1 = await async_client.get("/workspaces?limit=2&offset=0")
        assert res1.status_code == 200
        data1 = res1.json()
        assert len(data1["items"]) == 2
        assert data1["total"] == 5
        assert data1["limit"] == 2
        assert data1["offset"] == 0

        # Second page, limit 2, offset 2
        res2 = await async_client.get("/workspaces?limit=2&offset=2")
        assert res2.status_code == 200
        data2 = res2.json()
        assert len(data2["items"]) == 2
        assert data2["total"] == 5

        # Offset past end
        res3 = await async_client.get("/workspaces?limit=10&offset=10")
        assert res3.status_code == 200
        data3 = res3.json()
        assert len(data3["items"]) == 0
        assert data3["total"] == 5


class TestWorkspaceUpdate:
    """Test PATCH /workspaces/{id} endpoint."""

    async def test_update_workspace_name_and_description(
        self, async_client: AsyncClient
    ) -> None:
        create_res = await async_client.post(
            "/workspaces",
            json={"name": "Old Name", "description": "Old Desc"},
        )
        workspace_id = create_res.json()["id"]

        patch_res = await async_client.patch(
            f"/workspaces/{workspace_id}",
            json={"name": "New Name", "description": "New Desc"},
        )
        assert patch_res.status_code == 200
        data = patch_res.json()
        assert data["name"] == "New Name"
        assert data["description"] == "New Desc"

    async def test_update_nonexistent_workspace_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        random_id = str(uuid.uuid4())
        response = await async_client.patch(
            f"/workspaces/{random_id}",
            json={"name": "Ghost Workspace"},
        )
        assert response.status_code == 404


class TestWorkspaceDeletion:
    """Test DELETE /workspaces/{id} endpoint and cascade behavior."""

    async def test_delete_workspace_success(
        self, async_client: AsyncClient
    ) -> None:
        create_res = await async_client.post(
            "/workspaces",
            json={"name": "To be deleted"},
        )
        workspace_id = create_res.json()["id"]

        delete_res = await async_client.delete(f"/workspaces/{workspace_id}")
        assert delete_res.status_code == 204

        # Confirm 404 afterwards
        get_res = await async_client.get(f"/workspaces/{workspace_id}")
        assert get_res.status_code == 404

    async def test_delete_nonexistent_workspace_returns_404(
        self, async_client: AsyncClient
    ) -> None:
        random_id = str(uuid.uuid4())
        response = await async_client.delete(f"/workspaces/{random_id}")
        assert response.status_code == 404

    async def test_cascade_delete_removes_associated_documents(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        # Create workspace
        create_res = await async_client.post(
            "/workspaces",
            json={"name": "Workspace with documents"},
        )
        workspace_id_str = create_res.json()["id"]
        workspace_id = uuid.UUID(workspace_id_str)

        # Attach documents directly in database session
        doc1 = Document(
            workspace_id=workspace_id,
            filename="architecture.pdf",
            file_type="pdf",
            status="uploaded",
        )
        doc2 = Document(
            workspace_id=workspace_id,
            filename="notes.md",
            file_type="md",
            status="indexed",
        )
        db_session.add_all([doc1, doc2])
        await db_session.commit()

        # Delete workspace via API
        delete_res = await async_client.delete(f"/workspaces/{workspace_id_str}")
        assert delete_res.status_code == 204

        # Verify documents are also removed from DB
        db_session.expire_all()
        doc1_db = await db_session.get(Document, doc1.id)
        doc2_db = await db_session.get(Document, doc2.id)
        assert doc1_db is None
        assert doc2_db is None

    async def test_delete_workspace_across_fresh_session_cascades_and_detaches_conversations(
        self, db_engine: AsyncEngine
    ) -> None:
        session_factory = async_sessionmaker(
            bind=db_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )

        async with session_factory() as s1:
            ws = Workspace(name="Full Cascade WS")
            s1.add(ws)
            await s1.flush()

            doc = Document(
                workspace_id=ws.id,
                filename="notes.txt",
                file_type="txt",
                status="indexed",
            )
            s1.add(doc)
            await s1.flush()

            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=0,
                content="Cascade test chunk content.",
                char_count=27,
                token_count=4,
            )
            s1.add(chunk)

            conv = Conversation(workspace_id=ws.id, title="Detached Thread")
            s1.add(conv)
            await s1.flush()

            msg = ChatMessage(
                conversation_id=conv.id,
                role="assistant",
                content="Historical reply",
                citations=[
                    {
                        "chunk_id": str(chunk.id),
                        "document_id": str(doc.id),
                        "document_name": "notes.txt",
                        "chunk_index": 0,
                        "content": "Cascade test chunk content.",
                        "similarity_score": 0.9,
                    }
                ],
            )
            s1.add(msg)
            await s1.commit()
            ws_id, doc_id, conv_id = ws.id, doc.id, conv.id

        # Delete workspace from a completely fresh session (unloaded relationships)
        async with session_factory() as s2:
            ws_to_delete = await s2.get(Workspace, ws_id)
            assert ws_to_delete is not None
            await s2.delete(ws_to_delete)
            await s2.commit()

        # Verify documents & chunks are gone, and conversation survives with workspace_id=None
        async with session_factory() as s3:
            assert await s3.get(Workspace, ws_id) is None
            assert await s3.get(Document, doc_id) is None
            remaining_chunks = (
                await s3.execute(
                    select(func.count(DocumentChunk.id)).where(
                        DocumentChunk.document_id == doc_id
                    )
                )
            ).scalar_one()
            assert remaining_chunks == 0

            detached_conv = await s3.get(Conversation, conv_id)
            assert detached_conv is not None
            assert detached_conv.workspace_id is None

    async def test_delete_user_across_fresh_session_cascades_all_owned_records(
        self, db_engine: AsyncEngine
    ) -> None:
        session_factory = async_sessionmaker(
            bind=db_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )

        async with session_factory() as s1:
            user = User(
                email="cascade-owner@example.com",
                hashed_password=hash_password("CascadePass123!"),
                role="user",
                is_active=True,
            )
            s1.add(user)
            await s1.flush()

            ws = Workspace(owner_id=user.id, name="User Owned Cascade WS")
            s1.add(ws)
            await s1.flush()

            doc = Document(
                workspace_id=ws.id,
                filename="owned_doc.txt",
                file_type="txt",
                status="indexed",
            )
            s1.add(doc)
            await s1.flush()

            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=0,
                content="Owned chunk vector data.",
                char_count=24,
                token_count=4,
                embedding=[0.1] * 1536,
            )
            s1.add(chunk)

            conv = Conversation(
                owner_id=user.id,
                workspace_id=ws.id,
                title="Owned Thread",
            )
            s1.add(conv)
            await s1.flush()

            msg = ChatMessage(
                conversation_id=conv.id,
                role="user",
                content="Hello owned thread",
            )
            s1.add(msg)
            await s1.commit()
            user_id, ws_id, doc_id, chunk_id, conv_id, msg_id = (
                user.id,
                ws.id,
                doc.id,
                chunk.id,
                conv.id,
                msg.id,
            )

        async with session_factory() as s2:
            user_to_delete = await s2.get(User, user_id)
            assert user_to_delete is not None
            await s2.delete(user_to_delete)
            await s2.commit()

        async with session_factory() as s3:
            assert await s3.get(User, user_id) is None
            assert await s3.get(Workspace, ws_id) is None
            assert await s3.get(Document, doc_id) is None
            assert await s3.get(DocumentChunk, chunk_id) is None
            assert await s3.get(Conversation, conv_id) is None
            assert await s3.get(ChatMessage, msg_id) is None

    async def test_delete_conversation_across_fresh_session_cascades_chat_messages(
        self, db_engine: AsyncEngine
    ) -> None:
        session_factory = async_sessionmaker(
            bind=db_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )

        async with session_factory() as s1:
            conv = Conversation(title="Thread Cascade Check")
            s1.add(conv)
            await s1.flush()
            m1 = ChatMessage(conversation_id=conv.id, role="user", content="Prompt")
            m2 = ChatMessage(conversation_id=conv.id, role="assistant", content="Reply")
            s1.add_all([m1, m2])
            await s1.commit()
            conv_id, m1_id, m2_id = conv.id, m1.id, m2.id

        async with session_factory() as s2:
            conv_to_delete = await s2.get(Conversation, conv_id)
            assert conv_to_delete is not None
            await s2.delete(conv_to_delete)
            await s2.commit()

        async with session_factory() as s3:
            assert await s3.get(Conversation, conv_id) is None
            assert await s3.get(ChatMessage, m1_id) is None
            assert await s3.get(ChatMessage, m2_id) is None


def test_alembic_migrations_match_models_without_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Alembic migrations 0001..0007 match SQLAlchemy models and downgrade cleanly."""
    backend_dir = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "alembic_drift_check.db"
        sync_url = f"sqlite:///{db_path.as_posix()}"
        monkeypatch.setenv("DATABASE_URL", sync_url)
        get_settings.cache_clear()
        try:
            cfg = Config(str(backend_dir / "alembic.ini"))
            cfg.set_main_option("script_location", str(backend_dir / "alembic"))
            command.upgrade(cfg, "head")

            engine = create_engine(sync_url)
            try:
                with engine.connect() as conn:
                    mc = MigrationContext.configure(
                        conn,
                        opts={"compare_type": True, "compare_server_default": True},
                    )
                    diff = compare_metadata(mc, Base.metadata)
                    assert diff == []
            finally:
                engine.dispose()

            # Verify clean downgrade from 0007 -> 0006 -> head
            command.downgrade(cfg, "0006")
            command.upgrade(cfg, "head")
        finally:
            get_settings.cache_clear()
