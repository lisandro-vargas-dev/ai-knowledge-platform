"""Hybrid search orchestration combining multi-query dense vector retrieval, BM25, RRF, and reranking."""

from __future__ import annotations

import asyncio
import inspect
import os
import time
import uuid
from typing import Any, Literal, Sequence

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.config import Settings, get_settings, is_mock_api_key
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

    def _is_relevance_floor_active(
        self,
        enforce_relevance_floor: bool | None = None,
    ) -> bool:
        """Determine whether calibrated dense/lexical relevance floors apply."""
        if enforce_relevance_floor is not None:
            return enforce_relevance_floor
        env_provider = os.environ.get("EMBEDDING_PROVIDER", "").strip().lower()
        cfg_provider = str(getattr(self.settings, "embedding_provider", "auto")).strip().lower()
        if env_provider == "mock" or cfg_provider == "mock":
            return False
        if env_provider == "openai" or cfg_provider == "openai":
            return True
        return not is_mock_api_key(getattr(self.settings, "openai_api_key", ""))

    def _passes_relevance_floor(
        self,
        *,
        dense_score: float | None,
        lexical_score: float | None,
        floor_active: bool,
    ) -> bool:
        """Apply calibrated dense & lexical relevance thresholds to filter noise."""
        if not floor_active:
            return True
        min_dense = float(getattr(self.settings, "rag_min_dense_similarity", 0.22))
        min_lex = float(getattr(self.settings, "rag_min_lexical_score", 0.40))
        dense_ok = dense_score is not None and float(dense_score) >= min_dense
        lex_ok = lexical_score is not None and float(lexical_score) >= min_lex
        return dense_ok or lex_ok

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

    @staticmethod
    def _build_retrieval_metrics(
        *,
        dense_retrieval_ms: float,
        lexical_retrieval_ms: float,
        rerank_ms: float,
        t_retrieval_start: float,
        chunks_retrieved: int,
        search_mode: str,
        candidates_retrieved: int = 0,
        reranked_count: int = 0,
    ) -> dict[str, Any]:
        """Build a standardized retrieval timing payload in milliseconds."""
        total_retrieval_ms = max(
            0.0, (time.perf_counter() - t_retrieval_start) * 1000.0
        )
        return {
            "dense_retrieval_ms": max(0.0, dense_retrieval_ms),
            "lexical_retrieval_ms": max(0.0, lexical_retrieval_ms),
            "rerank_ms": max(0.0, rerank_ms),
            "total_retrieval_ms": total_retrieval_ms,
            "chunks_retrieved": chunks_retrieved,
            "search_mode": search_mode,
            "candidates_retrieved": candidates_retrieved,
            "reranked_count": reranked_count,
        }

    async def _call_vector_search(
        self,
        *,
        session: AsyncSession,
        workspace_id: uuid.UUID,
        query_text: str,
        top_k: int,
        score_threshold: float,
        query_vector: list[float] | None = None,
    ) -> list[SearchResult]:
        fn = self.vector_search_service.similarity_search
        if query_vector is not None:
            try:
                sig = inspect.signature(fn)
                if "query_vector" in sig.parameters:
                    return await fn(
                        session=session,
                        workspace_id=workspace_id,
                        query_text=query_text,
                        top_k=top_k,
                        score_threshold=score_threshold,
                        query_vector=query_vector,
                    )
            except (TypeError, ValueError):
                pass
        return await fn(
            session=session,
            workspace_id=workspace_id,
            query_text=query_text,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    async def _batch_embed_queries(self, queries: list[str]) -> list[list[float]] | None:
        if len(queries) <= 1:
            return None
        embed_svc = getattr(self.vector_search_service, "embedding_service", None)
        if embed_svc is None:
            return None
        try:
            sig = inspect.signature(self.vector_search_service.similarity_search)
            if "query_vector" not in sig.parameters:
                return None
            vecs = await embed_svc.generate_embeddings(queries)
            if len(vecs) == len(queries):
                return vecs
        except Exception:
            return None
        return None

    async def search_multi_with_metrics(
        self,
        workspace_id: uuid.UUID,
        queries: Sequence[str],
        *,
        primary_query: str | None = None,
        top_k: int = 8,
        search_mode: str | None = None,
        score_threshold: float | None = None,
        enforce_relevance_floor: bool | None = None,
        llm_client: Any = None,
        session: AsyncSession | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Execute multi-query hybrid retrieval, relevance floor gating, and second-stage reranking."""
        active_session = self._resolve_session(session)
        resolved_mode = self._resolve_mode(search_mode)
        t_retrieval_start = time.perf_counter()

        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries or top_k <= 0:
            return [], self._build_retrieval_metrics(
                dense_retrieval_ms=0.0,
                lexical_retrieval_ms=0.0,
                rerank_ms=0.0,
                t_retrieval_start=t_retrieval_start,
                chunks_retrieved=0,
                search_mode=resolved_mode,
                candidates_retrieved=0,
                reranked_count=0,
            )

        main_query = primary_query or clean_queries[0]
        threshold = 0.0 if score_threshold is None else float(score_threshold)
        floor_active = self._is_relevance_floor_active(enforce_relevance_floor)

        if len(clean_queries) == 1:
            return await self._single_query_search(
                active_session=active_session,
                workspace_id=workspace_id,
                query=clean_queries[0],
                top_k=top_k,
                resolved_mode=resolved_mode,
                threshold=threshold,
                floor_active=floor_active,
                apply_reranker=True,
                llm_client=llm_client,
                t_retrieval_start=t_retrieval_start,
            )

        candidate_k = max(top_k * 3, 24)
        dense_retrieval_ms = 0.0
        lexical_retrieval_ms = 0.0
        chunks: list[DocumentChunk] = []
        chunk_map: dict[uuid.UUID, DocumentChunk] = {}
        doc_names: dict[uuid.UUID, str] = {}

        if resolved_mode in ("lexical", "hybrid"):
            await self._ensure_workspace_exists(active_session, workspace_id)
            chunks, chunk_map, doc_names = await self._fetch_workspace_chunks(
                active_session, workspace_id
            )
        else:
            await self._ensure_workspace_exists(active_session, workspace_id)

        batch_vectors: list[list[float]] | None = None
        if resolved_mode in ("semantic", "hybrid"):
            t_dense_start = time.perf_counter()
            batch_vectors = await self._batch_embed_queries(clean_queries)
            dense_retrieval_ms += (time.perf_counter() - t_dense_start) * 1000.0

        sub_query_rankings: list[
            tuple[int, float, list[tuple[DocumentChunk, float]], list[tuple[DocumentChunk, float]]]
        ] = []

        for idx, sub_q in enumerate(clean_queries):
            weight = 1.0 if idx == 0 else 0.90
            dense_tuples: list[tuple[DocumentChunk, float]] = []
            lexical_tuples: list[tuple[DocumentChunk, float]] = []

            if resolved_mode in ("semantic", "hybrid"):
                t_dense_start = time.perf_counter()
                q_vec = batch_vectors[idx] if batch_vectors is not None else None
                dense_hits = await self._call_vector_search(
                    session=active_session,
                    workspace_id=workspace_id,
                    query_text=sub_q,
                    top_k=candidate_k,
                    score_threshold=threshold,
                    query_vector=q_vec,
                )
                dense_retrieval_ms += (time.perf_counter() - t_dense_start) * 1000.0
                for item in dense_hits:
                    doc_names.setdefault(item.document_id, item.document_name)
                dense_tuples = [
                    (self._to_chunk_model(item, chunk_map), item.similarity_score)
                    for item in dense_hits
                ]

            if resolved_mode in ("lexical", "hybrid") and chunks:
                t_lex_start = time.perf_counter()
                lexical_tuples = await asyncio.to_thread(
                    self.lexical_search_service.rank_chunks,
                    query=sub_q,
                    chunks=chunks,
                    top_k=candidate_k,
                    doc_names=doc_names,
                )
                lexical_retrieval_ms += (time.perf_counter() - t_lex_start) * 1000.0

            sub_query_rankings.append((idx, weight, dense_tuples, lexical_tuples))

        t_rerank_start = time.perf_counter()
        d_weight = 1.0 if resolved_mode == "semantic" else (0.0 if resolved_mode == "lexical" else self.settings.dense_weight)
        l_weight = 1.0 if resolved_mode == "lexical" else (0.0 if resolved_mode == "semantic" else self.settings.lexical_weight)

        fused_entries = self.rerank_service.fuse_multi_rankings(
            sub_query_rankings,
            k=self.settings.rrf_k,
            dense_weight=d_weight,
            lexical_weight=l_weight,
            top_k=max(top_k * 3, 24),
        )
        candidates_retrieved = len(fused_entries)

        gated_candidates: list[dict[str, Any]] = []
        for entry in fused_entries:
            normalized = float(entry["normalized_score"])
            dense_sc = entry["dense_score"]
            lex_sc = entry["lexical_score"]
            if threshold > 0.0:
                score_to_check = (
                    float(dense_sc)
                    if resolved_mode == "semantic" and dense_sc is not None
                    else normalized
                )
                if score_to_check < threshold:
                    continue
            if not self._passes_relevance_floor(
                dense_score=dense_sc,
                lexical_score=lex_sc,
                floor_active=floor_active,
            ):
                continue

            chunk = entry["chunk"]
            gated_candidates.append(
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
                    "dense_score": dense_sc,
                    "lexical_score": lex_sc,
                    "dense_rank": entry["dense_rank"],
                    "lexical_rank": entry["lexical_rank"],
                    "match_type": entry["match_type"],
                    "matched_sub_queries": entry.get("matched_sub_queries", []),
                }
            )

        reranked = await self.rerank_service.rerank(
            gated_candidates,
            query=main_query,
            sub_queries=clean_queries,
            top_k=top_k,
            llm_client=llm_client,
            llm_rerank_enabled=bool(getattr(self.settings, "rag_llm_reranker_enabled", False)),
        )
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        return reranked, self._build_retrieval_metrics(
            dense_retrieval_ms=dense_retrieval_ms,
            lexical_retrieval_ms=lexical_retrieval_ms,
            rerank_ms=rerank_ms,
            t_retrieval_start=t_retrieval_start,
            chunks_retrieved=len(reranked),
            search_mode=resolved_mode,
            candidates_retrieved=candidates_retrieved,
            reranked_count=len(reranked),
        )

    async def _single_query_search(
        self,
        *,
        active_session: AsyncSession,
        workspace_id: uuid.UUID,
        query: str,
        top_k: int,
        resolved_mode: Literal["hybrid", "semantic", "lexical"],
        threshold: float,
        floor_active: bool,
        apply_reranker: bool,
        llm_client: Any,
        t_retrieval_start: float,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if resolved_mode == "semantic":
            t_dense_start = time.perf_counter()
            effective_thresh = (
                max(threshold, float(getattr(self.settings, "rag_min_dense_similarity", 0.22)))
                if floor_active
                else threshold
            )
            dense_results = await self._call_vector_search(
                session=active_session,
                workspace_id=workspace_id,
                query_text=query,
                top_k=top_k,
                score_threshold=effective_thresh,
            )
            dense_retrieval_ms = (time.perf_counter() - t_dense_start) * 1000.0
            formatted_semantic = [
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
            return formatted_semantic, self._build_retrieval_metrics(
                dense_retrieval_ms=dense_retrieval_ms,
                lexical_retrieval_ms=0.0,
                rerank_ms=0.0,
                t_retrieval_start=t_retrieval_start,
                chunks_retrieved=len(formatted_semantic),
                search_mode=resolved_mode,
                candidates_retrieved=len(formatted_semantic),
                reranked_count=len(formatted_semantic),
            )

        await self._ensure_workspace_exists(active_session, workspace_id)
        chunks, chunk_map, doc_names = await self._fetch_workspace_chunks(
            active_session,
            workspace_id,
        )

        if resolved_mode == "lexical":
            t_lexical_start = time.perf_counter()
            lexical_ranked = await asyncio.to_thread(
                self.lexical_search_service.rank_chunks,
                query=query,
                chunks=chunks,
                top_k=top_k,
                doc_names=doc_names,
            )
            lexical_retrieval_ms = (time.perf_counter() - t_lexical_start) * 1000.0
            formatted_lexical: list[dict[str, Any]] = []
            if lexical_ranked:
                max_bm25 = lexical_ranked[0][1]
                for rank, (chunk, bm25_score) in enumerate(
                    lexical_ranked[:top_k], start=1
                ):
                    normalized = (
                        min(1.0, bm25_score / max_bm25) if max_bm25 > 0.0 else 0.0
                    )
                    if threshold > 0.0 and normalized < threshold:
                        continue
                    if not self._passes_relevance_floor(
                        dense_score=None,
                        lexical_score=float(bm25_score),
                        floor_active=floor_active,
                    ):
                        continue
                    formatted_lexical.append(
                        {
                            "chunk_id": chunk.id,
                            "document_id": chunk.document_id,
                            "document_name": self._resolve_document_name(
                                chunk, doc_names
                            ),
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
            return formatted_lexical, self._build_retrieval_metrics(
                dense_retrieval_ms=0.0,
                lexical_retrieval_ms=lexical_retrieval_ms,
                rerank_ms=0.0,
                t_retrieval_start=t_retrieval_start,
                chunks_retrieved=len(formatted_lexical),
                search_mode=resolved_mode,
                candidates_retrieved=len(lexical_ranked),
                reranked_count=len(formatted_lexical),
            )

        # Hybrid mode: retrieve candidate pools from both dense and lexical passes, then fuse via RRF
        candidate_k = max(top_k * 3, 24) if apply_reranker else top_k * 2
        t_dense_start = time.perf_counter()
        dense_search_results = await self._call_vector_search(
            session=active_session,
            workspace_id=workspace_id,
            query_text=query,
            top_k=candidate_k,
            score_threshold=threshold,
        )
        dense_retrieval_ms = (time.perf_counter() - t_dense_start) * 1000.0
        for item in dense_search_results:
            doc_names.setdefault(item.document_id, item.document_name)

        dense_tuples = [
            (self._to_chunk_model(item, chunk_map), item.similarity_score)
            for item in dense_search_results
        ]

        t_lexical_start = time.perf_counter()
        lexical_tuples = await asyncio.to_thread(
            self.lexical_search_service.rank_chunks,
            query=query,
            chunks=chunks,
            top_k=candidate_k,
            doc_names=doc_names,
        )
        lexical_retrieval_ms = (time.perf_counter() - t_lexical_start) * 1000.0

        t_rerank_start = time.perf_counter()
        fused_results = self.rerank_service.fuse_rankings(
            dense_results=dense_tuples,
            lexical_results=lexical_tuples,
            k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            lexical_weight=self.settings.lexical_weight,
            top_k=candidate_k if apply_reranker else top_k,
        )
        candidates_retrieved = len(fused_results)

        formatted_hybrid: list[dict[str, Any]] = []
        for entry in fused_results:
            normalized = float(entry["normalized_score"])
            if threshold > 0.0 and normalized < threshold:
                continue
            if not self._passes_relevance_floor(
                dense_score=entry["dense_score"],
                lexical_score=entry["lexical_score"],
                floor_active=floor_active,
            ):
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

        if apply_reranker and formatted_hybrid:
            formatted_hybrid = await self.rerank_service.rerank(
                formatted_hybrid,
                query=query,
                sub_queries=[query],
                top_k=top_k,
                llm_client=llm_client,
                llm_rerank_enabled=bool(
                    getattr(self.settings, "rag_llm_reranker_enabled", False)
                ),
            )
        else:
            formatted_hybrid = formatted_hybrid[:top_k]

        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
        return formatted_hybrid, self._build_retrieval_metrics(
            dense_retrieval_ms=dense_retrieval_ms,
            lexical_retrieval_ms=lexical_retrieval_ms,
            rerank_ms=rerank_ms,
            t_retrieval_start=t_retrieval_start,
            chunks_retrieved=len(formatted_hybrid),
            search_mode=resolved_mode,
            candidates_retrieved=candidates_retrieved,
            reranked_count=len(formatted_hybrid),
        )

    async def search_with_metrics(
        self,
        workspace_id: uuid.UUID,
        query: str,
        top_k: int = 5,
        search_mode: str | None = None,
        score_threshold: float | None = None,
        *,
        session: AsyncSession | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Execute workspace-scoped retrieval and return ranked chunks plus timing metrics."""
        active_session = self._resolve_session(session)
        resolved_mode = self._resolve_mode(search_mode)
        t_retrieval_start = time.perf_counter()

        if top_k <= 0:
            return [], self._build_retrieval_metrics(
                dense_retrieval_ms=0.0,
                lexical_retrieval_ms=0.0,
                rerank_ms=0.0,
                t_retrieval_start=t_retrieval_start,
                chunks_retrieved=0,
                search_mode=resolved_mode,
            )

        threshold = 0.0 if score_threshold is None else float(score_threshold)
        floor_active = self._is_relevance_floor_active(None)
        return await self._single_query_search(
            active_session=active_session,
            workspace_id=workspace_id,
            query=query,
            top_k=top_k,
            resolved_mode=resolved_mode,
            threshold=threshold,
            floor_active=floor_active,
            apply_reranker=False,
            llm_client=None,
            t_retrieval_start=t_retrieval_start,
        )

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
        chunks, _ = await self.search_with_metrics(
            workspace_id=workspace_id,
            query=query,
            top_k=top_k,
            search_mode=search_mode,
            score_threshold=score_threshold,
            session=session,
        )
        return chunks
