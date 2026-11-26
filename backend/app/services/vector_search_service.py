"""Vector similarity search service using pgvector and in-memory fallback."""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from fastapi import HTTPException, status
from sqlalchemy import func, select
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


def _score_sqlite_vectors(
    rows: Sequence[Any],
    query_vector: list[float],
    score_threshold: float,
    top_k: int,
) -> list[SearchResult]:
    """Compute cosine similarities synchronously on a threadpool worker."""
    query_vec = np.asarray(query_vector, dtype=float)
    if query_vec.ndim != 1 or query_vec.size == 0 or not np.all(np.isfinite(query_vec)):
        return []
    q_norm = float(np.linalg.norm(query_vec))

    scored_items: list[tuple[float, Any]] = []
    for r in rows:
        emb = r.embedding
        if emb is None or not isinstance(emb, (list, tuple)) or len(emb) == 0:
            continue
        try:
            doc_vec = np.asarray(emb, dtype=float)
        except (TypeError, ValueError):
            continue
        if doc_vec.shape != query_vec.shape or not np.all(np.isfinite(doc_vec)):
            continue
        d_norm = float(np.linalg.norm(doc_vec))
        if q_norm > 0.0 and d_norm > 0.0:
            sim = float(np.dot(query_vec, doc_vec) / (q_norm * d_norm))
        else:
            sim = 0.0

        if math.isfinite(sim) and sim >= score_threshold:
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


class VectorSearchService:
    """Service layer for workspace-scoped vector similarity search."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()

    @staticmethod
    def _rows_to_results(rows: Sequence[Any], limit: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        for r in rows:
            if r.similarity_score is None:
                continue
            score = float(r.similarity_score)
            if not math.isfinite(score):
                continue
            results.append(
                SearchResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    document_name=r.document_name,
                    content=r.content,
                    similarity_score=score,
                    chunk_index=r.chunk_index,
                    metadata_json=r.metadata_json,
                )
            )
            if len(results) >= limit:
                break
        return results

    async def similarity_search(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        query_text: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        *,
        query_vector: list[float] | None = None,
    ) -> list[SearchResult]:
        """Execute scoped vector similarity search within a workspace."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        if top_k <= 0 or (
            query_vector is None and (not query_text or not query_text.strip())
        ):
            return []

        if query_vector is None:
            query_vector = await self.embedding_service.generate_embedding(query_text)

        dialect_name = session.get_bind().dialect.name
        is_postgres = dialect_name == "postgresql"

        if is_postgres:
            cosine_dist = DocumentChunk.embedding.cosine_distance(query_vector)
            similarity = (1 - cosine_dist).label("similarity_score")
            # Over-fetch candidates dynamically to mitigate global HNSW tenant post-filtering loss
            candidate_limit = max(top_k * 5, 50)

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
                .limit(candidate_limit)
            )

            rows = (await session.execute(stmt)).all()
            results = self._rows_to_results(rows, top_k)

            # Fallback against HNSW post-filter starvation on selective workspaces:
            # if fewer than top_k rows matched, verify if an exact workspace-scoped scan finds more.
            if len(results) < top_k:
                ws_count_stmt = (
                    select(func.count(DocumentChunk.id))
                    .join(Document, DocumentChunk.document_id == Document.id)
                    .where(
                        Document.workspace_id == workspace_id,
                        Document.status == "indexed",
                        DocumentChunk.embedding.is_not(None),
                    )
                )
                ws_total = int((await session.execute(ws_count_stmt)).scalar_one() or 0)
                if ws_total > len(results) and ws_total <= 5000:
                    # OFFSET 0 acts as an optimization barrier forcing PostgreSQL to filter
                    # workspace chunks first before scoring cosine distance.
                    ws_subq = (
                        select(
                            DocumentChunk.id.label("chunk_id"),
                            Document.id.label("document_id"),
                            Document.filename.label("document_name"),
                            DocumentChunk.content.label("content"),
                            DocumentChunk.embedding.label("embedding"),
                            DocumentChunk.chunk_index.label("chunk_index"),
                            DocumentChunk.metadata_json.label("metadata_json"),
                        )
                        .join(Document, DocumentChunk.document_id == Document.id)
                        .where(
                            Document.workspace_id == workspace_id,
                            Document.status == "indexed",
                            DocumentChunk.embedding.is_not(None),
                        )
                        .offset(0)
                        .subquery("ws_scoped_chunks")
                    )
                    exact_dist = ws_subq.c.embedding.cosine_distance(query_vector)
                    exact_sim = (1 - exact_dist).label("similarity_score")
                    exact_stmt = (
                        select(
                            ws_subq.c.chunk_id,
                            ws_subq.c.document_id,
                            ws_subq.c.document_name,
                            ws_subq.c.content,
                            exact_sim,
                            ws_subq.c.chunk_index,
                            ws_subq.c.metadata_json,
                        )
                        .where((1 - exact_dist) >= score_threshold)
                        .order_by(exact_dist.asc())
                        .limit(top_k)
                    )
                    exact_rows = (await session.execute(exact_stmt)).all()
                    return self._rows_to_results(exact_rows, top_k)

            return results

        # SQLite / fallback path: retrieve candidate chunks and offload NumPy cosine scoring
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

        rows = (await session.execute(stmt)).all()
        return await asyncio.to_thread(
            _score_sqlite_vectors,
            rows,
            query_vector,
            score_threshold,
            top_k,
        )
