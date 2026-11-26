"""Text chunking service with recursive splitting and configurable overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List

from app.services.text_extractor import ExtractedSection

# Patterns for detecting section/chapter headings
_HEADING_PATTERNS = [
    # Markdown headings
    re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE),
    # "Capítulo X", "Chapter X", "CAPÍTULO X"
    re.compile(
        r"^(Cap[íi]tulo|Chapter|CAPÍTULO|CHAPTER)\s+(\d+|[IVXLCDM]+)[.:)—–\-]?\s*(.*)",
        re.IGNORECASE | re.MULTILINE,
    ),
    # "Prólogo", "Epílogo", "Introducción", "Conclusión", etc.
    re.compile(
        r"^(Prólogo|Prologue|Epílogo|Epilogue|Introducción|Introduction|Conclusión|Conclusion|Prefacio|Preface|Apéndice|Appendix)\b[.:)—–\-]?\s*(.*)",
        re.IGNORECASE | re.MULTILINE,
    ),
    # Numbered sections: "1.", "1.1", "2.3.1"
    re.compile(r"^(\d+(?:\.\d+)*)[.)\s]+\s*([A-ZÁÉÍÓÚÑ].{2,80})$", re.MULTILINE),
]


def detect_section_heading(text: str) -> str:
    """Detect the most prominent section/chapter heading in a text block.

    Returns the heading text or empty string if none found.
    """
    if not text:
        return ""
    # Check only the first ~500 chars for headings (they appear at the top)
    sample = text[:500]
    for pattern in _HEADING_PATTERNS:
        match = pattern.search(sample)
        if match:
            # Return the full matched heading line, cleaned up
            full_match = match.group(0).strip()
            # Limit length
            if len(full_match) > 120:
                full_match = full_match[:120]
            return full_match
    return ""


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
        min_chunk_chars: int = 120,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        if min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must be non-negative.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self._separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def chunk_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        start_index: int = 0,
        min_chunk_chars: int | None = None,
    ) -> List[ChunkItem]:
        """Split a string into chunks with overlap and consolidate micro-chunks."""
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

        return self._consolidate_chunks(
            results,
            start_index=start_index,
            min_chunk_chars=min_chunk_chars,
        )

    def chunk_sections(
        self,
        sections: List[ExtractedSection],
        min_chunk_chars: int | None = None,
    ) -> List[ChunkItem]:
        """Chunk multiple extracted sections while preserving sequence and metadata."""
        all_chunks: List[ChunkItem] = []
        current_index = 0
        current_section_heading = ""

        for section in sections:
            # Detect section heading from this section's content
            heading = detect_section_heading(section.content)
            if heading:
                current_section_heading = heading

            section_meta = dict(section.metadata)
            if current_section_heading:
                section_meta["section_heading"] = current_section_heading

            section_chunks = self.chunk_text(
                text=section.content,
                metadata=section_meta,
                start_index=current_index,
                min_chunk_chars=0,
            )
            all_chunks.extend(section_chunks)
            current_index += len(section_chunks)

        return self._consolidate_chunks(
            all_chunks,
            start_index=0,
            min_chunk_chars=min_chunk_chars,
        )

    def _consolidate_chunks(
        self,
        chunks: List[ChunkItem],
        start_index: int = 0,
        min_chunk_chars: int | None = None,
    ) -> List[ChunkItem]:
        """Consolidate micro-chunks (< min_chunk_chars) forward or backward."""
        if len(chunks) <= 1:
            if len(chunks) == 1:
                chunks[0].chunk_index = start_index
            return chunks

        threshold = self.min_chunk_chars if min_chunk_chars is None else min_chunk_chars
        if threshold <= 0:
            for idx, chunk in enumerate(chunks):
                chunk.chunk_index = start_index + idx
            return chunks

        max_ceiling = int(self.chunk_size * 1.25)
        consolidated = list(chunks)

        # 1. Forward consolidation for leading and intermediate micro-chunks
        i = 0
        while i < len(consolidated) - 1:
            if consolidated[i].char_count < threshold:
                combined_content = f"{consolidated[i].content}\n\n{consolidated[i + 1].content}"
                if len(combined_content) <= max_ceiling:
                    merged_meta = {**consolidated[i + 1].metadata, **consolidated[i].metadata}
                    merged_chunk = self._create_chunk(
                        index=0,
                        content=combined_content,
                        metadata=merged_meta,
                    )
                    consolidated[i + 1] = merged_chunk
                    consolidated.pop(i)
                    continue
            i += 1

        # 2. Backward consolidation for trailing micro-chunk
        if len(consolidated) > 1 and consolidated[-1].char_count < threshold:
            prev_chunk = consolidated[-2]
            last_chunk = consolidated[-1]
            combined_content = f"{prev_chunk.content}\n\n{last_chunk.content}"
            if len(combined_content) <= max_ceiling:
                merged_meta = {**last_chunk.metadata, **prev_chunk.metadata}
                consolidated[-2] = self._create_chunk(
                    index=0,
                    content=combined_content,
                    metadata=merged_meta,
                )
                consolidated.pop()

        # 3. Re-index sequentially from start_index
        for idx, chunk in enumerate(consolidated):
            chunk.chunk_index = start_index + idx

        return consolidated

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
