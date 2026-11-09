"""Text chunking service with recursive splitting and configurable overlap."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

from app.services.text_extractor import ExtractedSection


@dataclass
class ChunkItem:
    """Represents a generated text chunk with metrics and metadata."""

    chunk_index: int
    content: str
    char_count: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """Configurable text chunker with overlap and recursive splitting."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def chunk_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        start_index: int = 0,
    ) -> List[ChunkItem]:
        """Split a string into chunks with overlap."""
        clean_text = text.strip()
        if not clean_text:
            return []

        meta = dict(metadata or {})
        if len(clean_text) <= self.chunk_size:
            return [self._create_chunk(start_index, clean_text, meta)]

        splits = self._split_text(clean_text, self._separators)
        chunks_text = self._merge_splits(splits)

        results: List[ChunkItem] = []
        for idx, chunk_str in enumerate(chunks_text):
            results.append(self._create_chunk(start_index + idx, chunk_str, meta))

        return results

    def chunk_sections(
        self,
        sections: List[ExtractedSection],
    ) -> List[ChunkItem]:
        """Chunk multiple extracted sections while preserving sequence and metadata."""
        all_chunks: List[ChunkItem] = []
        current_index = 0

        for section in sections:
            section_chunks = self.chunk_text(
                text=section.content,
                metadata=section.metadata,
                start_index=current_index,
            )
            all_chunks.extend(section_chunks)
            current_index += len(section_chunks)

        return all_chunks

    def _create_chunk(
        self,
        index: int,
        content: str,
        metadata: dict[str, Any],
    ) -> ChunkItem:
        word_count = len(content.split())
        return ChunkItem(
            chunk_index=index,
            content=content,
            char_count=len(content),
            token_count=max(1, word_count) if content else 0,
            metadata=dict(metadata),
        )

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the best matching separator."""
        separator = separators[-1]
        new_separators: list[str] = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        good_splits: list[str] = []
        for s in splits:
            if not s:
                continue
            # Re-attach separator if not character-level
            piece = s + separator if separator else s
            if len(piece) <= self.chunk_size:
                good_splits.append(piece)
            else:
                if new_separators:
                    good_splits.extend(self._split_text(piece, new_separators))
                else:
                    # Hard slice if no more separators
                    step = max(1, self.chunk_size - self.chunk_overlap)
                    for j in range(0, len(piece), step):
                        good_splits.append(piece[j : j + self.chunk_size])

        return good_splits

    def _merge_splits(self, splits: list[str]) -> list[str]:
        """Merge split tokens into chunks of chunk_size with overlap."""
        docs: list[str] = []
        current_doc: list[str] = []
        total = 0

        for piece in splits:
            piece_len = len(piece)
            if total + piece_len > self.chunk_size:
                if current_doc:
                    doc = "".join(current_doc).strip()
                    if doc:
                        docs.append(doc)

                    # Backtrack to satisfy chunk_overlap
                    while total > self.chunk_overlap and current_doc:
                        removed = current_doc.pop(0)
                        total -= len(removed)

                current_doc.append(piece)
                total += piece_len
            else:
                current_doc.append(piece)
                total += piece_len

        if current_doc:
            doc = "".join(current_doc).strip()
            if doc:
                docs.append(doc)

        return docs
