"""Unit tests for conversation_service CRUD and sliding-window memory logic."""

from __future__ import annotations

import uuid

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.workspace import Workspace
from app.services import conversation_service

pytestmark = pytest.mark.anyio


class TestConversationCRUD:
    """Tests for conversation creation, retrieval, listing, updating, and deletion."""

    async def test_create_conversation_defaults_and_workspace_link(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Memory WS")
        db_session.add(ws)
        await db_session.commit()
        await db_session.refresh(ws)

        conv_default = await conversation_service.create_conversation(db_session)
        assert conv_default.title == "New Conversation"
        assert conv_default.workspace_id is None

        conv_scoped = await conversation_service.create_conversation(
            db_session,
            title="  Mars Notes  ",
            workspace_id=ws.id,
        )
        assert conv_scoped.title == "Mars Notes"
        assert conv_scoped.workspace_id == ws.id

    async def test_create_conversation_missing_workspace_raises_404(
        self, db_session: AsyncSession
    ) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await conversation_service.create_conversation(
                db_session,
                workspace_id=uuid.uuid4(),
            )
        assert exc_info.value.status_code == 404

    async def test_get_conversation_not_found_raises_404(
        self, db_session: AsyncSession
    ) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await conversation_service.get_conversation(db_session, uuid.uuid4())
        assert exc_info.value.status_code == 404

    async def test_list_conversations_filtered_and_ordered_by_updated_at(
        self, db_session: AsyncSession
    ) -> None:
        ws1 = Workspace(name="WS 1")
        ws2 = Workspace(name="WS 2")
        db_session.add_all([ws1, ws2])
        await db_session.commit()

        c1 = await conversation_service.create_conversation(
            db_session, title="First", workspace_id=ws1.id
        )
        c2 = await conversation_service.create_conversation(
            db_session, title="Second", workspace_id=ws1.id
        )
        c3 = await conversation_service.create_conversation(
            db_session, title="Other WS", workspace_id=ws2.id
        )

        # Updating c1 moves it ahead of c2
        await conversation_service.update_conversation_title(
            db_session, c1.id, "First Updated"
        )

        ws1_convs = await conversation_service.list_conversations(
            db_session, workspace_id=ws1.id
        )
        assert [c.id for c in ws1_convs] == [c1.id, c2.id]
        assert ws1_convs[0].title == "First Updated"

        all_convs = await conversation_service.list_conversations(db_session)
        assert {c.id for c in all_convs} == {c1.id, c2.id, c3.id}

        paged = await conversation_service.list_conversations(
            db_session, limit=1, offset=1
        )
        assert len(paged) == 1

    async def test_update_conversation_title_empty_rejected(
        self, db_session: AsyncSession
    ) -> None:
        conv = await conversation_service.create_conversation(db_session)
        with pytest.raises(HTTPException) as exc_info:
            await conversation_service.update_conversation_title(
                db_session, conv.id, "   "
            )
        assert exc_info.value.status_code == 422

    async def test_auto_title_conversation_only_replaces_default_title(
        self, db_session: AsyncSession
    ) -> None:
        conv = await conversation_service.create_conversation(db_session)
        long_prompt = "What is the exact altitude of Olympus Mons on the surface of Mars?"
        updated = await conversation_service.auto_title_conversation(
            db_session, conv.id, long_prompt
        )
        assert updated.title == long_prompt[:40]
        assert len(updated.title) == 40

        # Subsequent call does not overwrite non-default title
        again = await conversation_service.auto_title_conversation(
            db_session, conv.id, "Completely different follow-up question"
        )
        assert again.title == long_prompt[:40]

    async def test_delete_conversation_cascades_and_workspace_delete_sets_null(
        self, db_session: AsyncSession
    ) -> None:
        ws = Workspace(name="Transient WS")
        db_session.add(ws)
        await db_session.commit()
        await db_session.refresh(ws)

        conv = await conversation_service.create_conversation(
            db_session, title="Survives WS Delete", workspace_id=ws.id
        )
        await conversation_service.save_message(
            db_session, conv.id, role="user", content="Hello"
        )
        await db_session.commit()

        # Deleting workspace sets conversation.workspace_id to NULL rather than deleting it
        await db_session.delete(ws)
        await db_session.commit()
        await db_session.refresh(conv)
        assert conv.workspace_id is None

        # Deleting conversation removes it and its messages
        await conversation_service.delete_conversation(db_session, conv.id)
        await db_session.commit()
        with pytest.raises(HTTPException) as exc_info:
            await conversation_service.get_conversation(db_session, conv.id)
        assert exc_info.value.status_code == 404


class TestConversationMessagesAndSlidingWindow:
    """Tests for message persistence, citations, and sliding-window history retrieval."""

    async def test_save_message_validates_role_and_preserves_citations(
        self, db_session: AsyncSession
    ) -> None:
        conv = await conversation_service.create_conversation(db_session)
        with pytest.raises(ValueError, match="Invalid message role"):
            await conversation_service.save_message(
                db_session, conv.id, role="tool", content="Bad role"
            )

        citations = [
            {
                "chunk_id": str(uuid.uuid4()),
                "document_id": str(uuid.uuid4()),
                "document_name": "guide.md",
                "chunk_index": 0,
                "content": "Relevant snippet.",
                "similarity_score": 0.91,
            }
        ]
        user_msg = await conversation_service.save_message(
            db_session, conv.id, role="user", content="Explain guide"
        )
        assistant_msg = await conversation_service.save_message(
            db_session,
            conv.id,
            role="assistant",
            content="Here is the explanation.",
            citations=citations,
        )

        assert user_msg.citations is None
        assert assistant_msg.citations == citations

        messages = await conversation_service.get_messages_for_conversation(
            db_session, conv.id
        )
        assert [m.id for m in messages] == [user_msg.id, assistant_msg.id]

    async def test_get_recent_history_sliding_window_chronological_order(
        self, db_session: AsyncSession
    ) -> None:
        conv = await conversation_service.create_conversation(db_session)

        for i in range(15):
            role = "user" if i % 2 == 0 else "assistant"
            await conversation_service.save_message(
                db_session, conv.id, role=role, content=f"Turn {i}"
            )
        await db_session.commit()

        history = await conversation_service.get_recent_history(
            db_session, conv.id, limit=6
        )
        assert len(history) == 6
        assert [item["content"] for item in history] == [
            "Turn 9",
            "Turn 10",
            "Turn 11",
            "Turn 12",
            "Turn 13",
            "Turn 14",
        ]
        assert history[0] == {"role": "assistant", "content": "Turn 9"}
        assert history[-1] == {"role": "user", "content": "Turn 14"}

        assert (
            await conversation_service.get_recent_history(db_session, conv.id, limit=0)
            == []
        )
