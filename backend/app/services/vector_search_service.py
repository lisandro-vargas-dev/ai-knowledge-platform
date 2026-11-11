"""Vector similarity search service using pgvector and in-memory fallback."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Internal search result representation."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    content: str
    similarity_score: float
    chunk_index: int
    metadata_json: Optional[dict[str, Any]] = None
    match_type: Optional[str] = None
    combined_score: Optional[float] = None
    dense_score: Optional[float] = None
    lexical_score: Optional[float] = None
    dense_rank: Optional[int] = None
    lexical_rank: Optional[int] = None


class VectorSearchService:
    """Service layer for workspace-scoped vector similarity search."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()

    async def similarity_search(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        query_text: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """Alias for search_similar_chunks executing scoped vector similarity search."""
        return await self.search_similar_chunks(
            session=session,
            workspace_id=workspace_id,
            query_text=query_text,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    async def search_similar_chunks(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        query_text: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """Execute scoped vector similarity search within a workspace.

        1. Validates that the workspace exists.
        2. Generates the query embedding vector.
        3. Filters chunks strictly by workspace and status='indexed'.
        4. Calculates cosine similarity (via pgvector on PostgreSQL or NumPy in-memory on SQLite).
        5. Applies score thresholding, sorts descending, and returns top_k results.
        """
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        query_vector = await self.embedding_service.generate_embedding(query_text)

        dialect_name = session.get_bind().dialect.name
        is_postgres = dialect_name == "postgresql"

        if is_postgres:
            # Native pgvector cosine distance: cosine_similarity = 1 - cosine_distance
            cosine_dist = DocumentChunk.embedding.cosine_distance(query_vector)
            similarity = (1 - cosine_dist).label("similarity_score")

            stmt = (
                select(
                    DocumentChunk.id.label("chunk_id"),
                    Document.id.label("document_id"),
                    Document.filename.label("document_name"),
                    DocumentChunk.content,
                    similarity,
                    DocumentChunk.chunk_index,
                    DocumentChunk.metadata_json,
                )
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(
                    Document.workspace_id == workspace_id,
                    Document.status == "indexed",
                    DocumentChunk.embedding.is_not(None),
                    (1 - cosine_dist) >= score_threshold,
                )
                .order_by(cosine_dist.asc())
                .limit(top_k)
            )

            result = await session.execute(stmt)
            rows = result.all()

            return [
                SearchResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    document_name=r.document_name,
                    content=r.content,
                    similarity_score=float(r.similarity_score),
                    chunk_index=r.chunk_index,
                    metadata_json=r.metadata_json,
                )
                for r in rows
            ]

        # SQLite / fallback path: retrieve candidate chunks and compute cosine similarity in memory
        stmt = (
            select(
                DocumentChunk.id.label("chunk_id"),
                Document.id.label("document_id"),
                Document.filename.label("document_name"),
                DocumentChunk.content,
                DocumentChunk.embedding,
                DocumentChunk.chunk_index,
                DocumentChunk.metadata_json,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.workspace_id == workspace_id,
                Document.status == "indexed",
                DocumentChunk.embedding.is_not(None),
            )
        )

        result = await session.execute(stmt)
        rows = result.all()

        query_vec = np.array(query_vector, dtype=float)
        q_norm = float(np.linalg.norm(query_vec))

        scored_items: list[tuple[float, Any]] = []
        for r in rows:
            emb = r.embedding
            if emb is None:
                continue
            doc_vec = np.array(emb, dtype=float)
            d_norm = float(np.linalg.norm(doc_vec))
            if q_norm > 0 and d_norm > 0:
                sim = float(np.dot(query_vec, doc_vec) / (q_norm * d_norm))
            else:
                sim = 0.0

            if sim >= score_threshold:
                scored_items.append((sim, r))

        scored_items.sort(key=lambda x: x[0], reverse=True)

        return [
            SearchResult(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_name=r.document_name,
                content=r.content,
                similarity_score=sim,
                chunk_index=r.chunk_index,
                metadata_json=r.metadata_json,
            )
            for sim, r in scored_items[:top_k]
        ]
