"""Integration tests for Workspace persistence and REST API endpoints."""

from __future__ import annotations

import uuid
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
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
