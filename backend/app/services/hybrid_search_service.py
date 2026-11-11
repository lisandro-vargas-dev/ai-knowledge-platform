"""Hybrid search orchestration combining dense vector retrieval, BM25, and RRF."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.config import Settings, get_settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.lexical_search_service import LexicalSearchService
from app.services.rerank_service import RerankService
from app.services.vector_search_service import SearchResult, VectorSearchService

ALLOWED_SEARCH_MODES = frozenset({"hybrid", "semantic", "lexical"})


class HybridSearchService:
    """Orchestrates workspace-scoped hybrid, semantic, and lexical chunk retrieval."""

    def __init__(
        self,
        session: AsyncSession | None = None,
        vector_search_service: VectorSearchService | None = None,
        lexical_search_service: LexicalSearchService | None = None,
        rerank_service: RerankService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.session = session
        self.vector_search_service = vector_search_service or VectorSearchService()
        self.lexical_search_service = lexical_search_service or LexicalSearchService()
        self.rerank_service = rerank_service or RerankService()
        self.settings = settings or get_settings()

    def _resolve_session(self, session: AsyncSession | None) -> AsyncSession:
        active_session = session if session is not None else self.session
        if active_session is None:
            raise ValueError(
                "An AsyncSession must be provided either at initialization or to search()."
            )
        return active_session

    def _resolve_mode(self, search_mode: str | None) -> Literal["hybrid", "semantic", "lexical"]:
        mode = search_mode if search_mode is not None else self.settings.hybrid_search_default_mode
        if mode not in ALLOWED_SEARCH_MODES:
            raise ValueError(
                f"Invalid search_mode '{mode}'. Allowed values: {sorted(ALLOWED_SEARCH_MODES)}."
            )
        if not self.settings.hybrid_search_enabled and mode == "hybrid":
            return "semantic"
        return mode  # type: ignore[return-value]

    async def _ensure_workspace_exists(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
    ) -> None:
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

    @staticmethod
    def _build_workspace_chunks_stmt(workspace_id: uuid.UUID) -> Any:
        """Build workspace chunk query excluding heavy vector embeddings."""
        return (
            select(DocumentChunk, Document.filename)
            .options(defer(DocumentChunk.embedding))
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.workspace_id == workspace_id,
                Document.status == "indexed",
            )
            .order_by(DocumentChunk.chunk_index.asc(), DocumentChunk.id.asc())
        )

    async def _fetch_workspace_chunks(
        self,
        session: AsyncSession,
        workspace_id: uuid.UUID,
    ) -> tuple[list[DocumentChunk], dict[uuid.UUID, DocumentChunk], dict[uuid.UUID, str]]:
        """Load indexed DocumentChunk records and parent filenames for a workspace."""
        stmt = self._build_workspace_chunks_stmt(workspace_id)
        rows = (await session.execute(stmt)).all()

        chunks: list[DocumentChunk] = []
        chunk_map: dict[uuid.UUID, DocumentChunk] = {}
        doc_names: dict[uuid.UUID, str] = {}
        for chunk, filename in rows:
            chunks.append(chunk)
            chunk_map[chunk.id] = chunk
            doc_names[chunk.document_id] = filename
        return chunks, chunk_map, doc_names

    @staticmethod
    def _to_chunk_model(
        result: SearchResult,
        chunk_map: dict[uuid.UUID, DocumentChunk],
    ) -> DocumentChunk:
        existing = chunk_map.get(result.chunk_id)
        if existing is not None:
            return existing
        return DocumentChunk(
            id=result.chunk_id,
            document_id=result.document_id,
            chunk_index=result.chunk_index,
            content=result.content,
            char_count=len(result.content),
            token_count=0,
            metadata_json=result.metadata_json,
        )

    @staticmethod
    def _resolve_document_name(
        chunk: DocumentChunk,
        doc_names: dict[uuid.UUID, str],
    ) -> str:
        if chunk.document_id in doc_names:
            return doc_names[chunk.document_id]
        doc = getattr(chunk, "document", None)
        if doc is not None and getattr(doc, "filename", None):
            return str(doc.filename)
        return "Unknown Document"

    async def search(
        self,
        workspace_id: uuid.UUID,
        query: str,
        top_k: int = 5,
        search_mode: str | None = None,
        score_threshold: float | None = None,
        *,
        session: AsyncSession | None = None,
    ) -> list[dict[str, Any]]:
        """Execute workspace-scoped retrieval in hybrid, semantic, or lexical mode."""
        active_session = self._resolve_session(session)
        resolved_mode = self._resolve_mode(search_mode)
        if top_k <= 0:
            return []

        threshold = 0.0 if score_threshold is None else float(score_threshold)

        if resolved_mode == "semantic":
            dense_results = await self.vector_search_service.similarity_search(
                session=active_session,
                workspace_id=workspace_id,
                query_text=query,
                top_k=top_k,
                score_threshold=threshold,
            )
            return [
                {
                    "chunk_id": item.chunk_id,
                    "document_id": item.document_id,
                    "document_name": item.document_name,
                    "chunk_index": item.chunk_index,
                    "content": item.content,
                    "metadata_json": item.metadata_json,
                    "similarity_score": item.similarity_score,
                    "combined_score": item.similarity_score,
                    "normalized_score": item.similarity_score,
                    "dense_score": item.similarity_score,
                    "lexical_score": None,
                    "dense_rank": rank,
                    "lexical_rank": None,
                    "match_type": "semantic",
                }
                for rank, item in enumerate(dense_results[:top_k], start=1)
            ]

        await self._ensure_workspace_exists(active_session, workspace_id)
        chunks, chunk_map, doc_names = await self._fetch_workspace_chunks(
            active_session,
            workspace_id,
        )

        if resolved_mode == "lexical":
            lexical_ranked = self.lexical_search_service.rank_chunks(
                query=query,
                chunks=chunks,
                top_k=top_k,
            )
            if not lexical_ranked:
                return []

            max_bm25 = lexical_ranked[0][1]
            formatted_lexical: list[dict[str, Any]] = []
            for rank, (chunk, bm25_score) in enumerate(lexical_ranked[:top_k], start=1):
                normalized = min(1.0, bm25_score / max_bm25) if max_bm25 > 0.0 else 0.0
                if threshold > 0.0 and normalized < threshold:
                    continue
                formatted_lexical.append(
                    {
                        "chunk_id": chunk.id,
                        "document_id": chunk.document_id,
                        "document_name": self._resolve_document_name(chunk, doc_names),
                        "chunk_index": chunk.chunk_index,
                        "content": chunk.content,
                        "metadata_json": chunk.metadata_json,
                        "similarity_score": normalized,
                        "combined_score": normalized,
                        "normalized_score": normalized,
                        "dense_score": None,
                        "lexical_score": float(bm25_score),
                        "dense_rank": None,
                        "lexical_rank": rank,
                        "match_type": "lexical",
                    }
                )
            return formatted_lexical

        # Hybrid mode: retrieve candidate pools from both dense and lexical passes, then fuse via RRF
        candidate_k = top_k * 2
        dense_search_results = await self.vector_search_service.similarity_search(
            session=active_session,
            workspace_id=workspace_id,
            query_text=query,
            top_k=candidate_k,
            score_threshold=threshold,
        )
        for item in dense_search_results:
            doc_names.setdefault(item.document_id, item.document_name)

        dense_tuples = [
            (self._to_chunk_model(item, chunk_map), item.similarity_score)
            for item in dense_search_results
        ]

        lexical_tuples = self.lexical_search_service.rank_chunks(
            query=query,
            chunks=chunks,
            top_k=candidate_k,
        )

        fused_results = self.rerank_service.fuse_rankings(
            dense_results=dense_tuples,
            lexical_results=lexical_tuples,
            k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            lexical_weight=self.settings.lexical_weight,
            top_k=top_k,
        )

        formatted_hybrid: list[dict[str, Any]] = []
        for entry in fused_results:
            normalized = float(entry["normalized_score"])
            if threshold > 0.0 and normalized < threshold:
                continue
            chunk = entry["chunk"]
            formatted_hybrid.append(
                {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "document_name": self._resolve_document_name(chunk, doc_names),
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "metadata_json": chunk.metadata_json,
                    "similarity_score": normalized,
                    "combined_score": float(entry["combined_score"]),
                    "normalized_score": normalized,
                    "dense_score": entry["dense_score"],
                    "lexical_score": entry["lexical_score"],
                    "dense_rank": entry["dense_rank"],
                    "lexical_rank": entry["lexical_rank"],
                    "match_type": entry["match_type"],
                }
            )
        return formatted_hybrid
