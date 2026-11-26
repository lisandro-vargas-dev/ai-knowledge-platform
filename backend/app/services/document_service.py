"""Document service managing ingestion, text extraction, chunking, and queries."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from typing import Any, List, Literal, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.schemas.document import DocumentChunkItemRead, DocumentChunksResponse
from app.services.embedding_service import EmbeddingService
from app.services.metadata_extractor_service import (
    DocumentMetadata,
    MetadataExtractorService,
    build_ficha_text,
)
from app.services.text_chunker import (
    ChunkItem,
    TextChunker,
    estimate_tokens,
    extract_document_headings,
)
from app.services.text_extractor import (
    CorruptedDocumentError,
    EmptyDocumentError,
    TextExtractor,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)


class DocumentService:
    """Service layer coordinating document lifecycle and persistence."""

    def __init__(
        self,
        extractor: Optional[TextExtractor] = None,
        chunker: Optional[TextChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
        metadata_extractor: Optional[MetadataExtractorService] = None,
    ) -> None:
        self.extractor = extractor or TextExtractor()
        self.chunker = chunker or TextChunker()
        self.embedding_service = embedding_service or EmbeddingService()
        self.metadata_extractor = metadata_extractor or MetadataExtractorService()

    @staticmethod
    def compute_content_hash(content: bytes) -> str:
        """Compute deterministic SHA-256 hex digest of raw uploaded document bytes."""
        return hashlib.sha256(content).hexdigest()

    def _extract_and_chunk(
        self,
        filename: str,
        content: bytes,
    ) -> Tuple[str, List[ChunkItem], str, dict[str, Any], List[str]]:
        """Validate file type, extract readable text in one pass, and split into chunks.

        Returns (file_type, chunks, full_text, native_metadata, structural_headings).
        """
        try:
            file_type, sections, native_metadata = self.extractor.extract_document_data(
                filename, content
            )
            chunks = self.chunker.chunk_sections(sections)
            structural_headings = extract_document_headings(sections)
        except UnsupportedFileTypeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except EmptyDocumentError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except (CorruptedDocumentError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Malformed or corrupted file '{filename}': {exc}",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to process document '{filename}': {exc}",
            ) from exc

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Document contains no extractable text.",
            )

        full_text = "\n\n".join(s.content for s in sections)
        return file_type, chunks, full_text, native_metadata, structural_headings

    @staticmethod
    def _build_enriched_text(
        filename: str,
        metadata: DocumentMetadata,
        chunk: ChunkItem,
    ) -> str:
        """Build contextually enriched text for embedding and lexical indexing."""
        parts = [f"Documento: {filename}"]
        if metadata.title:
            parts.append(f"Título: {metadata.title}")
        if metadata.authors:
            parts.append(f"Autor: {metadata.authors}")
        section = chunk.metadata.get("section_heading", "")
        if section:
            parts.append(f"Sección: {section}")
        header = " | ".join(parts)
        return f"{header}\n\n{chunk.content}"

    @staticmethod
    def _make_ficha_chunk(filename: str, metadata: DocumentMetadata) -> ChunkItem:
        """Create a ChunkItem for Chunk #0 (Ficha del Documento)."""
        ficha_text = build_ficha_text(filename, metadata)
        return ChunkItem(
            chunk_index=0,
            content=ficha_text,
            char_count=len(ficha_text),
            token_count=max(1, estimate_tokens(ficha_text)),
            metadata={
                "chunk_type": "ficha",
                "filename": filename,
                "title": metadata.title,
                "authors": metadata.authors,
                "organizations_and_mentions": metadata.organizations_and_mentions,
                "document_type": metadata.document_type,
                "date_or_location": metadata.date_or_location,
                "summary": metadata.summary,
                "table_of_contents": list(metadata.table_of_contents),
            },
        )

    @staticmethod
    def _shift_chunks(chunks: List[ChunkItem], offset: int = 1) -> List[ChunkItem]:
        """Shift chunk indices by the given offset."""
        for chunk in chunks:
            chunk.chunk_index += offset
        return chunks

    @staticmethod
    async def _find_existing_by_hash(
        session: AsyncSession,
        workspace_id: uuid.UUID,
        content_hash: str,
    ) -> Optional[Document]:
        """Find an existing non-failed document in the workspace matching content_hash."""
        stmt = (
            select(Document)
            .where(
                Document.workspace_id == workspace_id,
                Document.content_hash == content_hash,
                Document.status != "failed",
            )
            .order_by(Document.created_at.desc())
            .limit(1)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    @staticmethod
    def _raise_duplicate_conflict(existing: Document) -> None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": (
                    f"Document '{existing.filename}' with identical content already exists "
                    "in this workspace."
                ),
                "existing_document_id": str(existing.id),
                "filename": existing.filename,
            },
        )

    async def ingest_document(
        self,
        workspace_id: uuid.UUID,
        filename: str,
        content: bytes,
        session: AsyncSession,
        *,
        on_duplicate: Literal["reject", "replace"] = "reject",
    ) -> Document:
        """Process an uploaded document: deduplicate, extract text, chunk, embed, and persist."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        content_hash = self.compute_content_hash(content)
        existing_doc = await self._find_existing_by_hash(
            session, workspace_id, content_hash
        )
        if existing_doc is not None and on_duplicate == "reject":
            self._raise_duplicate_conflict(existing_doc)

        file_type, chunks, full_text, native_metadata, structural_headings = (
            await asyncio.to_thread(self._extract_and_chunk, filename, content)
        )

        metadata = await self.metadata_extractor.extract(
            filename,
            full_text,
            native_metadata,
            structural_headings=structural_headings,
        )
        ficha_chunk = self._make_ficha_chunk(filename, metadata)
        self._shift_chunks(chunks, offset=1)
        for chunk in chunks:
            chunk.metadata["filename"] = filename
            if metadata.title:
                chunk.metadata["title"] = metadata.title
            if metadata.authors:
                chunk.metadata["authors"] = metadata.authors
        all_chunks = [ficha_chunk] + chunks

        texts_to_embed = [
            self._build_enriched_text(filename, metadata, item)
            for item in all_chunks
        ]

        # When creating a new document (not replacing), record the processing row before embedding
        # so transient embedding failures are surfaced as a 'failed' document record.
        document: Optional[Document] = None
        if existing_doc is None:
            document = Document(
                workspace_id=workspace_id,
                filename=filename,
                file_type=file_type,
                content_hash=None,
                status="processing",
            )
            session.add(document)
            await session.flush()
            await session.refresh(document)

        try:
            embeddings = await self.embedding_service.generate_embeddings(texts_to_embed)
        except Exception as exc:
            logger.error(
                "Embedding generation failed for document '%s': %s",
                filename,
                exc,
            )
            if document is not None:
                document.status = "failed"
                document.error_message = f"Failed to generate embeddings: {exc}"
                await session.commit()
            elif session.in_transaction():
                await session.rollback()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Document chunk embedding generation failed: {exc}",
            ) from exc

        if existing_doc is not None:
            # Atomic replacement only after extraction and embeddings succeed
            await session.delete(existing_doc)
            await session.flush()
            document = Document(
                workspace_id=workspace_id,
                filename=filename,
                file_type=file_type,
                content_hash=content_hash,
                status="indexed",
                error_message=None,
            )
            session.add(document)
            await session.flush()
        else:
            assert document is not None
            document.content_hash = content_hash
            document.status = "indexed"
            document.error_message = None

        chunk_models = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=item.chunk_index,
                content=item.content,
                char_count=item.char_count or len(item.content),
                token_count=item.token_count or max(1, estimate_tokens(item.content)),
                metadata_json=item.metadata,
                embedding=embeddings[i] if i < len(embeddings) else None,
            )
            for i, item in enumerate(all_chunks)
        ]
        session.add_all(chunk_models)

        await session.flush()
        await session.refresh(document)
        return document

    async def ingest_documents(
        self,
        workspace_id: uuid.UUID,
        files: List[Tuple[str, bytes]],
        session: AsyncSession,
        *,
        on_duplicate: Literal["reject", "replace"] = "reject",
    ) -> List[Tuple[Document, int, int]]:
        """Atomically validate, deduplicate, extract, embed, and persist multiple documents."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        # Phase 1: Deduplicate, extract, and chunk every file before DB writes or LLM calls
        prepared: List[
            Tuple[
                str,
                str,
                str,
                int,
                List[ChunkItem],
                str,
                dict[str, Any],
                List[str],
                Optional[Document],
            ]
        ] = []
        seen_batch_hashes: dict[str, str] = {}

        for filename, content in files:
            content_hash = self.compute_content_hash(content)
            if content_hash in seen_batch_hashes:
                if on_duplicate == "reject":
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail={
                            "message": (
                                f"Duplicate file '{filename}' matches '{seen_batch_hashes[content_hash]}' "
                                "within the same upload batch."
                            ),
                            "existing_document_id": None,
                            "filename": seen_batch_hashes[content_hash],
                        },
                    )
            else:
                seen_batch_hashes[content_hash] = filename

            existing_doc = await self._find_existing_by_hash(
                session, workspace_id, content_hash
            )
            if existing_doc is not None and on_duplicate == "reject":
                self._raise_duplicate_conflict(existing_doc)

            file_type, chunks, full_text, native_metadata, structural_headings = (
                await asyncio.to_thread(self._extract_and_chunk, filename, content)
            )
            prepared.append(
                (
                    filename,
                    file_type,
                    content_hash,
                    len(content),
                    chunks,
                    full_text,
                    native_metadata,
                    structural_headings,
                    existing_doc,
                )
            )

        # If on_duplicate='replace' and identical files appeared in the same batch, keep last occurrence
        if on_duplicate == "replace":
            deduped: list[Any] = []
            seen_final: set[str] = set()
            for entry in reversed(prepared):
                chash = entry[2]
                if chash in seen_final:
                    continue
                seen_final.add(chash)
                deduped.append(entry)
            deduped.reverse()
            prepared = deduped

        # Phase 2: Extract metadata, build ficha chunks, generate embeddings
        embedded_batches: List[
            Tuple[
                str,
                str,
                str,
                int,
                List[ChunkItem],
                List[List[float]],
                Optional[Document],
            ]
        ] = []
        for (
            filename,
            file_type,
            content_hash,
            size_bytes,
            chunks,
            full_text,
            native_metadata,
            structural_headings,
            existing_doc,
        ) in prepared:
            metadata = await self.metadata_extractor.extract(
                filename,
                full_text,
                native_metadata,
                structural_headings=structural_headings,
            )
            ficha_chunk = self._make_ficha_chunk(filename, metadata)
            self._shift_chunks(chunks, offset=1)
            for chunk in chunks:
                chunk.metadata["filename"] = filename
                if metadata.title:
                    chunk.metadata["title"] = metadata.title
                if metadata.authors:
                    chunk.metadata["authors"] = metadata.authors
            all_chunks = [ficha_chunk] + chunks

            texts_to_embed = [
                self._build_enriched_text(filename, metadata, item)
                for item in all_chunks
            ]
            try:
                embeddings = await self.embedding_service.generate_embeddings(texts_to_embed)
            except Exception as exc:
                logger.error(
                    "Embedding generation failed during multi-file upload for '%s': %s",
                    filename,
                    exc,
                )
                if session.in_transaction():
                    await session.rollback()
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Document chunk embedding generation failed for '{filename}': {exc}",
                ) from exc
            embedded_batches.append(
                (
                    filename,
                    file_type,
                    content_hash,
                    size_bytes,
                    all_chunks,
                    embeddings,
                    existing_doc,
                )
            )

        # Phase 3: Persist all documents and chunks atomically
        results: List[Tuple[Document, int, int]] = []
        deleted_ids: set[uuid.UUID] = set()
        for (
            filename,
            file_type,
            content_hash,
            size_bytes,
            all_chunks,
            embeddings,
            existing_doc,
        ) in embedded_batches:
            if existing_doc is not None and existing_doc.id not in deleted_ids:
                deleted_ids.add(existing_doc.id)
                await session.delete(existing_doc)
                await session.flush()

            document = Document(
                workspace_id=workspace_id,
                filename=filename,
                file_type=file_type,
                content_hash=content_hash,
                status="indexed",
                error_message=None,
            )
            session.add(document)
            await session.flush()

            chunk_models = [
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=item.chunk_index,
                    content=item.content,
                    char_count=item.char_count or len(item.content),
                    token_count=item.token_count or max(1, estimate_tokens(item.content)),
                    metadata_json=item.metadata,
                    embedding=embeddings[i] if i < len(embeddings) else None,
                )
                for i, item in enumerate(all_chunks)
            ]
            session.add_all(chunk_models)
            await session.flush()
            await session.refresh(document)
            results.append((document, len(chunk_models), size_bytes))

        return results

    async def list_documents_with_stats(
        self,
        workspace_id: uuid.UUID,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Tuple[Document, int, int]], int]:
        """List workspace documents along with workspace-scoped chunk counts and byte sizes."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        count_query = (
            select(func.count(Document.id))
            .where(Document.workspace_id == workspace_id)
        )
        total = (await session.execute(count_query)).scalar_one()

        stats_subq = (
            select(
                DocumentChunk.document_id.label("doc_id"),
                func.count(DocumentChunk.id).label("chunk_count"),
                func.coalesce(func.sum(DocumentChunk.char_count), 0).label("file_size_bytes"),
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.workspace_id == workspace_id)
            .group_by(DocumentChunk.document_id)
            .subquery()
        )

        query = (
            select(
                Document,
                func.coalesce(stats_subq.c.chunk_count, 0).label("chunk_count"),
                func.coalesce(stats_subq.c.file_size_bytes, 0).label("file_size_bytes"),
            )
            .outerjoin(stats_subq, Document.id == stats_subq.c.doc_id)
            .where(Document.workspace_id == workspace_id)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(query)
        rows = [
            (doc, int(chunk_count), int(file_size_bytes))
            for doc, chunk_count, file_size_bytes in result.all()
        ]
        return rows, int(total)

    async def get_document(
        self,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        session: AsyncSession,
    ) -> Tuple[Document, int]:
        """Retrieve a document and its chunk count."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        query = select(Document).where(
            Document.id == document_id,
            Document.workspace_id == workspace_id,
        )
        document = (await session.execute(query)).scalar_one_or_none()
        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found in workspace '{workspace_id}'.",
            )

        chunk_count, _ = await self.get_document_stats(document_id, session)
        return document, chunk_count

    async def get_document_stats(
        self,
        document_id: uuid.UUID,
        session: AsyncSession,
    ) -> Tuple[int, int]:
        """Compute chunk count and extracted character byte count for a document."""
        stats_stmt = select(
            func.count(DocumentChunk.id),
            func.coalesce(func.sum(DocumentChunk.char_count), 0),
        ).where(DocumentChunk.document_id == document_id)
        chunk_count, size_bytes = (await session.execute(stats_stmt)).one()
        return int(chunk_count), int(size_bytes)

    @staticmethod
    def _build_document_chunks_stmt(
        document_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        """Build paginated chunk query deferring heavy vector embedding column."""
        return (
            select(
                DocumentChunk,
                DocumentChunk.embedding.is_not(None).label("has_embedding"),
            )
            .options(defer(DocumentChunk.embedding))
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc(), DocumentChunk.id.asc())
            .limit(limit)
            .offset(offset)
        )

    async def _fetch_paginated_chunks(
        self,
        session: AsyncSession,
        document_id: uuid.UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Tuple[DocumentChunk, bool]], int]:
        """Execute shared paginated chunk count + row query without loading embeddings."""
        count_stmt = select(func.count(DocumentChunk.id)).where(
            DocumentChunk.document_id == document_id
        )
        total = int((await session.execute(count_stmt)).scalar_one())
        stmt = self._build_document_chunks_stmt(
            document_id=document_id,
            limit=limit,
            offset=offset,
        )
        rows = [
            (chunk, bool(has_embedding))
            for chunk, has_embedding in (await session.execute(stmt)).all()
        ]
        return rows, total

    async def get_workspace_document_chunks(
        self,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[DocumentChunk], int]:
        """Retrieve paginated chunks for an ingested workspace document."""
        await self.get_document(workspace_id, document_id, session)
        rows, total = await self._fetch_paginated_chunks(
            session, document_id, limit=limit, offset=offset
        )
        return [chunk for chunk, _ in rows], total

    async def get_document_chunks(
        self,
        db: AsyncSession,
        document_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
        workspace_id: uuid.UUID | None = None,
    ) -> DocumentChunksResponse:
        """Inspect paginated document chunks without loading vector embeddings."""
        document = await db.get(Document, document_id)
        if document is None or (
            workspace_id is not None and document.workspace_id != workspace_id
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )

        rows, total_chunks = await self._fetch_paginated_chunks(
            db, document_id, limit=limit, offset=offset
        )
        chunk_items = [
            DocumentChunkItemRead(
                id=chunk.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                character_count=chunk.char_count,
                has_embedding=has_embedding,
                metadata_json=chunk.metadata_json,
                created_at=chunk.created_at,
            )
            for chunk, has_embedding in rows
        ]

        return DocumentChunksResponse(
            document_id=document.id,
            filename=document.filename,
            total_chunks=total_chunks,
            limit=limit,
            offset=offset,
            chunks=chunk_items,
        )

    async def delete_document(
        self,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        session: AsyncSession,
    ) -> None:
        """Delete a document and all associated chunks."""
        document, _ = await self.get_document(workspace_id, document_id, session)
        await session.delete(document)
        await session.flush()
