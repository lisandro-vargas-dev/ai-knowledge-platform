"""Document service managing ingestion, text extraction, chunking, and queries."""

from __future__ import annotations

import logging
import uuid
from typing import Any, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.schemas.document import DocumentChunkItemRead, DocumentChunksResponse
from app.services.embedding_service import EmbeddingService
from app.services.text_chunker import ChunkItem, TextChunker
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
    ) -> None:
        self.extractor = extractor or TextExtractor()
        self.chunker = chunker or TextChunker()
        self.embedding_service = embedding_service or EmbeddingService()

    def _extract_and_chunk(
        self,
        filename: str,
        content: bytes,
    ) -> Tuple[str, List[ChunkItem]]:
        """Validate file type, extract readable text, and split into chunks."""
        try:
            file_type = self.extractor.get_file_type(filename)
            sections = self.extractor.extract(filename, content)
            chunks = self.chunker.chunk_sections(sections)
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
        return file_type, chunks

    async def ingest_document(
        self,
        workspace_id: uuid.UUID,
        filename: str,
        content: bytes,
        session: AsyncSession,
    ) -> Document:
        """Process an uploaded document: extract text, chunk it, and persist."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        file_type, chunks = self._extract_and_chunk(filename, content)

        # Create document record only after text extraction & chunking succeed
        document = Document(
            workspace_id=workspace_id,
            filename=filename,
            file_type=file_type,
            status="processing",
        )
        session.add(document)
        await session.flush()
        await session.refresh(document)

        chunk_texts = [item.content for item in chunks]
        try:
            embeddings = await self.embedding_service.generate_embeddings(chunk_texts)
        except Exception as exc:
            logger.error(
                "Embedding generation failed for document '%s': %s",
                filename,
                exc,
            )
            document.status = "failed"
            document.error_message = f"Failed to generate embeddings: {exc}"
            await session.commit()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Document chunk embedding generation failed: {exc}",
            ) from exc

        chunk_models = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=item.chunk_index,
                content=item.content,
                char_count=item.char_count,
                token_count=item.token_count,
                metadata_json=item.metadata,
                embedding=embeddings[i] if i < len(embeddings) else None,
            )
            for i, item in enumerate(chunks)
        ]
        session.add_all(chunk_models)
        document.status = "indexed"
        document.error_message = None

        await session.flush()
        await session.refresh(document)
        return document

    async def ingest_documents(
        self,
        workspace_id: uuid.UUID,
        files: List[Tuple[str, bytes]],
        session: AsyncSession,
    ) -> List[Tuple[Document, int, int]]:
        """Atomically validate, extract, embed, and persist multiple uploaded documents."""
        workspace = await session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{workspace_id}' not found.",
            )

        # Phase 1: Validate, extract, and chunk every file before DB writes or LLM calls
        prepared: List[Tuple[str, str, int, List[ChunkItem]]] = []
        for filename, content in files:
            file_type, chunks = self._extract_and_chunk(filename, content)
            prepared.append((filename, file_type, len(content), chunks))

        # Phase 2: Generate embeddings for all files before inserting DB rows
        embedded_batches: List[
            Tuple[str, str, int, List[ChunkItem], List[List[float]]]
        ] = []
        for filename, file_type, size_bytes, chunks in prepared:
            chunk_texts = [item.content for item in chunks]
            try:
                embeddings = await self.embedding_service.generate_embeddings(chunk_texts)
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
            embedded_batches.append((filename, file_type, size_bytes, chunks, embeddings))

        # Phase 3: Persist all documents and chunks atomically
        results: List[Tuple[Document, int, int]] = []
        for filename, file_type, size_bytes, chunks, embeddings in embedded_batches:
            document = Document(
                workspace_id=workspace_id,
                filename=filename,
                file_type=file_type,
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
                    char_count=item.char_count,
                    token_count=item.token_count,
                    metadata_json=item.metadata,
                    embedding=embeddings[i] if i < len(embeddings) else None,
                )
                for i, item in enumerate(chunks)
            ]
            session.add_all(chunk_models)
            await session.flush()
            await session.refresh(document)
            results.append((document, len(chunk_models), size_bytes))

        return results

    async def list_documents(
        self,
        workspace_id: uuid.UUID,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Document], int]:
        """List documents in a workspace with pagination."""
        rows, total = await self.list_documents_with_stats(
            workspace_id=workspace_id,
            session=session,
            limit=limit,
            offset=offset,
        )
        return [doc for doc, _, _ in rows], total

    async def list_documents_with_stats(
        self,
        workspace_id: uuid.UUID,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Tuple[Document, int, int]], int]:
        """List workspace documents along with calculated chunk counts and byte sizes."""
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

        chunk_count_query = (
            select(func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id == document_id)
        )
        chunk_count = (await session.execute(chunk_count_query)).scalar_one()
        return document, int(chunk_count)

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

        count_query = (
            select(func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id == document_id)
        )
        total = (await session.execute(count_query)).scalar_one()

        query = (
            select(DocumentChunk)
            .options(defer(DocumentChunk.embedding))
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc(), DocumentChunk.id.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(query)
        chunks = list(result.scalars().all())
        return chunks, int(total)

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

        count_stmt = select(func.count(DocumentChunk.id)).where(
            DocumentChunk.document_id == document_id
        )
        total_chunks = int((await db.execute(count_stmt)).scalar_one())

        stmt = self._build_document_chunks_stmt(
            document_id=document_id,
            limit=limit,
            offset=offset,
        )
        rows = (await db.execute(stmt)).all()

        chunk_items = [
            DocumentChunkItemRead(
                id=chunk.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                character_count=chunk.char_count,
                has_embedding=bool(has_embedding),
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
