"""Text chunking service with recursive splitting, heading tracking, and overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Sequence

from app.services.text_extractor import ExtractedSection

# Patterns for detecting section/chapter headings
_HEADING_PATTERNS = [
    # Markdown headings (# .. ####)
    re.compile(r"^(#{1,4})\s+(.+)$"),
    # "Capítulo X", "Chapter X", "Parte X", "Sección X", "Anexo X"
    re.compile(
        r"^(Cap[íi]tulo|Chapter|Parte|Part|Secci[óo]n|Section|Anexo)\s+"
        r"(\d+|[IVXLCDM]+|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|"
        r"primero|segundo|tercero|cuarto|quinto|one|two|three|four|five)\b[.:)—–\-]?\s*(.*)$",
        re.IGNORECASE,
    ),
    # Named structural sections in Spanish & English
    re.compile(
        r"^(Pr[óo]logo|Prologue|Ep[íi]logo|Epilogue|Introducci[óo]n|Introduction|"
        r"Conclusi[óo]n|Conclusions?|Prefacio|Preface|Ap[ée]ndice|Appendix|"
        r"[ÍI]ndice(?:\s+de\s+contenidos?)?|Tabla\s+de\s+[Cc]ontenidos?|"
        r"Table\s+of\s+Contents|Bibliograf[íi]a|Bibliography|Referencias|References|"
        r"Acerca\s+del\s+Autor|About\s+the\s+Author|Glosario|Glossary|"
        r"Agradecimientos|Acknowledgments?|Resumen|Abstract)\b[.:)—–\-]?\s*(.*)$",
        re.IGNORECASE,
    ),
    # Numbered sections: "1.", "1.1", "2.3.1 Title"
    re.compile(r"^(\d+(?:\.\d+)*)[.)]\s+([A-ZÁÉÍÓÚÜÑ][^\n]{2,78})$"),
]

_ALL_CAPS_HEADING_RE = re.compile(
    r"^[A-ZÁÉÍÓÚÜÑ0-9][A-ZÁÉÍÓÚÜÑ0-9\s:,\-–—/()]{2,78}$"
)
_TOC_CUES_RE = re.compile(
    r"(?:^|\b)(?:[íi]ndice|tabla\s+de\s+contenidos?|table\s+of\s+contents|contenido|contents)(?:\b|:)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively using ~4 characters per token."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def _match_heading_line(line: str) -> str:
    """Return cleaned heading string if a single line is a structural heading, else ''."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return ""
    for pattern in _HEADING_PATTERNS:
        match = pattern.match(stripped)
        if match:
            # Avoid misclassifying long numbered prose sentences as section headings
            if pattern is _HEADING_PATTERNS[-1] and (
                stripped.endswith(",") or stripped.endswith(";") or len(stripped.split()) > 12
            ):
                continue
            return stripped[:120]

    # Standalone ALL-CAPS heading (at least 2 alpha chars, no lowercase, no trailing sentence period)
    if (
        4 <= len(stripped) <= 80
        and not stripped.endswith((".", ",", ";"))
        and _ALL_CAPS_HEADING_RE.match(stripped)
        and sum(1 for ch in stripped if ch.isalpha()) >= 3
        and not re.fullmatch(r"[IVXLCDM\s\-–—]+", stripped)
    ):
        return stripped
    return ""


def detect_section_heading(text: str) -> str:
    """Detect the most prominent section/chapter heading in the top of a text block."""
    if not text:
        return ""
    sample = text[:500]
    for line in sample.splitlines():
        heading = _match_heading_line(line)
        if heading:
            return heading
    return ""


def extract_document_headings(
    sections: Sequence[ExtractedSection],
    *,
    max_items: int = 25,
) -> list[str]:
    """Scan all extracted sections for structural headings, preserving order without duplicates."""
    headings: list[str] = []
    seen: set[str] = set()
    for section in sections:
        in_code_fence = False
        for raw_line in section.content.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("```"):
                in_code_fence = not in_code_fence
                continue
            if in_code_fence:
                continue
            heading = _match_heading_line(stripped)
            if not heading:
                continue
            key = heading.lower()
            if key not in seen:
                seen.add(key)
                headings.append(heading)
                if len(headings) >= max_items:
                    return headings
    return headings


def _is_toc_like(text: str) -> bool:
    """Return True if a chunk appears to be a Table of Contents / Índice."""
    if not text:
        return False
    if _TOC_CUES_RE.search(text[:200]):
        return True
    chapter_mentions = len(
        re.findall(r"\b(?:cap[íi]tulo|chapter|pr[óo]logo|ep[íi]logo)\b", text, re.IGNORECASE)
    )
    return chapter_mentions >= 3


def _looks_like_cover(text: str) -> bool:
    """Return True if a short Page 1 chunk resembles a document cover / title page."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return 1 <= len(lines) <= 6 and len(text) < 280


@dataclass
class ChunkItem:
    """Represents a generated text chunk with metrics and metadata."""

    chunk_index: int
    content: str
    char_count: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """Configurable text chunker with overlap, heading tracking, and recursive splitting."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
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

    @staticmethod
    def _split_section_by_headings(
        content: str,
        initial_heading: str,
    ) -> list[tuple[str, str]]:
        """Split a section's text whenever a structural heading line appears (preserving TOC blocks)."""
        stripped_content = content.strip()
        if not stripped_content:
            return []

        # Keep Table of Contents blocks intact under their TOC heading instead of shattering each line
        if _TOC_CUES_RE.search(stripped_content[:200]):
            lines = [ln.strip() for ln in stripped_content.splitlines() if ln.strip()]
            long_prose_lines = [ln for ln in lines if len(ln) > 160]
            if not long_prose_lines:
                toc_heading = detect_section_heading(stripped_content) or initial_heading
                return [(toc_heading, stripped_content)]

        blocks: list[tuple[str, list[str]]] = []
        current_heading = initial_heading
        current_lines: list[str] = []
        in_code_fence = False

        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_fence = not in_code_fence
                current_lines.append(line)
                continue

            matched_heading = "" if in_code_fence else _match_heading_line(stripped)
            if matched_heading and matched_heading != current_heading:
                prior_text = "\n".join(current_lines).strip()
                if prior_text:
                    blocks.append((current_heading, current_lines))
                current_heading = matched_heading
                current_lines = [line]
            else:
                if matched_heading and not current_heading:
                    current_heading = matched_heading
                current_lines.append(line)

        tail_text = "\n".join(current_lines).strip()
        if tail_text:
            blocks.append((current_heading, current_lines))

        return [(heading, "\n".join(lines).strip()) for heading, lines in blocks]

    def chunk_sections(
        self,
        sections: List[ExtractedSection],
        min_chunk_chars: int | None = None,
    ) -> List[ChunkItem]:
        """Chunk multiple extracted sections while tracking headings per heading block."""
        all_chunks: List[ChunkItem] = []
        current_index = 0
        current_section_heading = ""

        for section in sections:
            heading_blocks = self._split_section_by_headings(
                section.content,
                current_section_heading,
            )
            if not heading_blocks:
                continue

            for block_heading, block_text in heading_blocks:
                if block_heading:
                    current_section_heading = block_heading
                section_meta = dict(section.metadata)
                if block_heading:
                    section_meta["section_heading"] = block_heading

                section_chunks = self.chunk_text(
                    text=block_text,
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

    @staticmethod
    def _can_merge_chunks(chunk_a: ChunkItem, chunk_b: ChunkItem) -> bool:
        """Guard against merging across distinct sections or merging Page 1 cover into TOC."""
        heading_a = str(chunk_a.metadata.get("section_heading") or "").strip()
        heading_b = str(chunk_b.metadata.get("section_heading") or "").strip()
        if heading_a and heading_b and heading_a != heading_b:
            return False
        if heading_a != heading_b and (heading_a or heading_b):
            return False

        page_a = chunk_a.metadata.get("page_number")
        page_b = chunk_b.metadata.get("page_number")
        if page_a == 1 and isinstance(page_b, int) and page_b > 1:
            if _is_toc_like(chunk_b.content) or (
                not heading_a and _looks_like_cover(chunk_a.content)
            ):
                return False

        return True

    @staticmethod
    def _merge_chunk_metadata(first: ChunkItem, second: ChunkItem) -> dict[str, Any]:
        """Merge metadata cleanly without overwriting newer section headings or page ranges."""
        merged = dict(first.metadata)
        for key, value in second.metadata.items():
            if key not in merged or not merged[key]:
                merged[key] = value

        heading = str(
            second.metadata.get("section_heading")
            or first.metadata.get("section_heading")
            or ""
        ).strip()
        if heading:
            merged["section_heading"] = heading

        p1 = first.metadata.get("page_number")
        p2 = second.metadata.get("page_number")
        if isinstance(p1, int) and isinstance(p2, int) and p1 != p2:
            merged["page_number"] = p1
            merged["page_start"] = min(p1, p2)
            merged["page_end"] = max(p1, p2)

        return merged

    def _consolidate_chunks(
        self,
        chunks: List[ChunkItem],
        start_index: int = 0,
        min_chunk_chars: int | None = None,
    ) -> List[ChunkItem]:
        """Consolidate micro-chunks (< min_chunk_chars) without crossing section or TOC boundaries."""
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

        # 1. Forward consolidation (and backward fallback when blocked by next heading boundary)
        i = 0
        while i < len(consolidated) - 1:
            if consolidated[i].char_count < threshold:
                next_chunk = consolidated[i + 1]
                if self._can_merge_chunks(consolidated[i], next_chunk):
                    combined_content = f"{consolidated[i].content}\n\n{next_chunk.content}"
                    if len(combined_content) <= max_ceiling:
                        merged_meta = self._merge_chunk_metadata(consolidated[i], next_chunk)
                        consolidated[i + 1] = self._create_chunk(
                            index=0,
                            content=combined_content,
                            metadata=merged_meta,
                        )
                        consolidated.pop(i)
                        continue
                if i > 0 and self._can_merge_chunks(consolidated[i - 1], consolidated[i]):
                    prev_chunk = consolidated[i - 1]
                    combined_prev = f"{prev_chunk.content}\n\n{consolidated[i].content}"
                    if len(combined_prev) <= max_ceiling:
                        merged_meta = self._merge_chunk_metadata(prev_chunk, consolidated[i])
                        consolidated[i - 1] = self._create_chunk(
                            index=0,
                            content=combined_prev,
                            metadata=merged_meta,
                        )
                        consolidated.pop(i)
                        continue
            i += 1

        # 2. Backward consolidation for trailing micro-chunk
        if len(consolidated) > 1 and consolidated[-1].char_count < threshold:
            prev_chunk = consolidated[-2]
            last_chunk = consolidated[-1]
            if self._can_merge_chunks(prev_chunk, last_chunk):
                combined_content = f"{prev_chunk.content}\n\n{last_chunk.content}"
                if len(combined_content) <= max_ceiling:
                    merged_meta = self._merge_chunk_metadata(prev_chunk, last_chunk)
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
        return ChunkItem(
            chunk_index=index,
            content=content,
            char_count=len(content),
            token_count=estimate_tokens(content) if content else 0,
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
                new_separators = separators[i + 1 :]
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        good_splits: list[str] = []
        for s in splits:
            if not s:
                continue
            piece = s + separator if separator else s
            if len(piece) <= self.chunk_size:
                good_splits.append(piece)
            else:
                if new_separators:
                    good_splits.extend(self._split_text(piece, new_separators))
                else:
                    step = max(1, self.chunk_size - self.chunk_overlap)
                    for j in range(0, len(piece), step):
                        good_splits.append(piece[j : j + self.chunk_size])

        return good_splits

    def _merge_splits(self, splits: list[str]) -> list[str]:
        """Merge split tokens into chunks bounded strictly by chunk_size with overlap."""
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

                    # Backtrack to satisfy chunk_overlap AND guarantee total + piece_len <= chunk_size
                    while (
                        total > self.chunk_overlap or total + piece_len > self.chunk_size
                    ) and current_doc:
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
