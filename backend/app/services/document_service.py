"""Document service managing ingestion, text extraction, chunking, and queries."""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.embedding_service import EmbeddingService
from app.services.text_chunker import TextChunker
from app.services.text_extractor import (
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

        try:
            file_type = self.extractor.get_file_type(filename)
        except UnsupportedFileTypeError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        # Create document record in processing state
        document = Document(
            workspace_id=workspace_id,
            filename=filename,
            file_type=file_type,
            status="processing",
        )
        session.add(document)
        await session.flush()
        await session.refresh(document)

        try:
            sections = self.extractor.extract(filename, content)
            chunks = self.chunker.chunk_sections(sections)

            if not chunks:
                document.status = "failed"
                document.error_message = "Document contains no extractable text."
            else:
                chunk_texts = [item.content for item in chunks]
                try:
                    embeddings = await self.embedding_service.generate_embeddings(
                        chunk_texts
                    )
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

        except HTTPException:
            raise

        except EmptyDocumentError as exc:
            document.status = "failed"
            document.error_message = str(exc)
            await session.flush()
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        except Exception as exc:
            document.status = "failed"
            document.error_message = f"Failed to extract document: {exc}"
            await session.flush()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to process document: {exc}",
            ) from exc

    async def list_documents(
        self,
        workspace_id: uuid.UUID,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Document], int]:
        """List documents in a workspace with pagination."""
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

        query = (
            select(Document)
            .where(Document.workspace_id == workspace_id)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(query)
        documents = list(result.scalars().all())
        return documents, total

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
        return document, chunk_count

    async def get_document_chunks(
        self,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[DocumentChunk], int]:
        """Retrieve paginated chunks for an ingested document."""
        # Ensure document exists in workspace
        await self.get_document(workspace_id, document_id, session)

        count_query = (
            select(func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id == document_id)
        )
        total = (await session.execute(count_query)).scalar_one()

        query = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(query)
        chunks = list(result.scalars().all())
        return chunks, total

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
