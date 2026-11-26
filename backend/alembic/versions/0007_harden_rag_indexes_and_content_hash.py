"""Harden RAG composite indexes, document content_hash, and Postgres FTS index.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-26 11:00:00.000000

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: Union[str, Sequence[str], None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add documents.content_hash, composite indexes, and Postgres FTS index."""
    with op.batch_alter_table("documents", schema=None) as batch_op:
        batch_op.add_column(sa.Column("content_hash", sa.String(length=64), nullable=True))
        batch_op.create_index(
            batch_op.f("ix_documents_content_hash"),
            ["content_hash"],
            unique=False,
        )
        batch_op.create_index(
            "ix_documents_workspace_content_hash",
            ["workspace_id", "content_hash"],
            unique=False,
        )
        batch_op.create_index(
            "ix_documents_workspace_status",
            ["workspace_id", "status"],
            unique=False,
        )

    op.create_index(
        "ix_document_chunks_document_chunk_index",
        "document_chunks",
        ["document_id", "chunk_index"],
        unique=False,
    )
    op.create_index(
        "ix_conversations_workspace_updated_at",
        "conversations",
        ["workspace_id", "updated_at"],
        unique=False,
    )
    op.create_index(
        "ix_chat_messages_conversation_created_at",
        "chat_messages",
        ["conversation_id", "created_at"],
        unique=False,
    )

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_fts_gin "
            "ON document_chunks USING gin (to_tsvector('simple', coalesce(content, '')))"
        )


def downgrade() -> None:
    """Revert documents.content_hash, composite indexes, and Postgres FTS index."""
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_content_fts_gin")

    op.drop_index("ix_chat_messages_conversation_created_at", table_name="chat_messages")
    op.drop_index("ix_conversations_workspace_updated_at", table_name="conversations")
    op.drop_index("ix_document_chunks_document_chunk_index", table_name="document_chunks")

    with op.batch_alter_table("documents", schema=None) as batch_op:
        batch_op.drop_index("ix_documents_workspace_status")
        batch_op.drop_index("ix_documents_workspace_content_hash")
        batch_op.drop_index(batch_op.f("ix_documents_content_hash"))
        batch_op.drop_column("content_hash")
