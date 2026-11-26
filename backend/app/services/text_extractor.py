"""Text extraction service for TXT, Markdown, and PDF documents."""

from __future__ import annotations

import io
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List

import pypdf


class UnsupportedFileTypeError(Exception):
    """Raised when an uploaded file extension is not supported."""


class EmptyDocumentError(Exception):
    """Raised when an uploaded file contains no text content."""


class CorruptedDocumentError(ValueError):
    """Raised when an uploaded file is malformed, corrupted, or unreadable."""


# Invisible control characters (ASCII control chars excluding \n, \t, plus soft hyphen and zero-width chars)
_CONTROL_CHARS_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200d\ufeff]"
)
# Horizontal whitespace collapsing (spaces, tabs, non-breaking spaces)
_MULTI_HSPACE_PATTERN = re.compile(r"[^\S\n\r]+")
# Loose punctuation: spaces preceding comma, period, colon, semicolon, question mark, exclamation mark
_LOOSE_PUNCTUATION_PATTERN = re.compile(r"[ \t]+([,.:;?!])")

# Roman numerals (I, II, III, IV, V, VI, VII, VIII, IX, X, XI, XII, ..., up to MMMM...)
_ROMAN_NUMERAL_PATTERN = (
    r"M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{1,3})"
    r"|M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{1,3})"
    r"|M{0,4}(?:CM|CD|D?C{1,3})"
    r"|M{1,4}"
)

# Page number line: solely digits or roman numerals, optionally surrounded by spaces, hyphens, dashes, dots
_PAGE_NUMBER_LINE_PATTERN = re.compile(
    rf"^[\s\-–—\.]*(?:[0-9]{{1,5}}|{_ROMAN_NUMERAL_PATTERN})[\s\-–—\.]*$",
    re.IGNORECASE,
)
_YEAR_LINE_PATTERN = re.compile(r"^(?:19|20)\d{2}$")

# Bullet / list item markers at line start
_LIST_ITEM_PATTERN = re.compile(r"^(\s*[-*•]|\s*\d+[\.\)])\s+")

# Hyphenation prefixes that represent intentional hyphenated compounds rather than line-wrap splits
_HYPHEN_COMPOUND_PREFIXES = frozenset(
    {
        "anti",
        "auto",
        "bi",
        "co",
        "counter",
        "cross",
        "e",
        "ex",
        "high",
        "inter",
        "low",
        "mid",
        "multi",
        "neo",
        "non",
        "over",
        "post",
        "pre",
        "pro",
        "re",
        "self",
        "semi",
        "sub",
        "super",
        "trans",
        "ultra",
        "under",
        "well",
    }
)
_HYPHEN_PREV_RE = re.compile(r"([A-Za-záéíóúüñÁÉÍÓÚÜÑ]{2,})-$")
_HYPHEN_NEXT_RE = re.compile(r"^[A-Za-záéíóúüñÁÉÍÓÚÜÑ]")


@dataclass
class ExtractedSection:
    """Represents a section of extracted text with associated metadata."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class TextExtractor:
    """Extracts text content and metadata from supported file types."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

    @classmethod
    def get_file_type(cls, filename: str) -> str:
        """Extract and validate normalized file extension without leading dot."""
        ext = Path(filename).suffix.lower()
        if not ext or ext not in cls.SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(cls.SUPPORTED_EXTENSIONS))
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{ext}'. Allowed formats: {allowed}"
            )
        return ext.lstrip(".")

    def extract(self, filename: str, content: bytes) -> List[ExtractedSection]:
        """Extract text and metadata sections from raw file bytes."""
        _, sections, _ = self.extract_document_data(filename, content)
        return sections

    def extract_document_data(
        self,
        filename: str,
        content: bytes,
    ) -> tuple[str, List[ExtractedSection], dict[str, Any]]:
        """Extract file_type, text sections, and native metadata in a single pass."""
        file_type = self.get_file_type(filename)

        if not content:
            raise EmptyDocumentError("Uploaded file is empty.")

        if file_type == "txt":
            return file_type, self._extract_txt(content), {}
        if file_type == "md":
            return file_type, self._extract_markdown(content), {}
        if file_type == "pdf":
            sections, native_metadata = self._extract_pdf_with_metadata(content)
            return file_type, sections, native_metadata
        raise UnsupportedFileTypeError(f"Unsupported file type: {file_type}")

    @classmethod
    def is_page_number_line(cls, line: str) -> bool:
        """Check if a line contains solely an isolated PDF page number."""
        stripped = line.strip()
        if not stripped:
            return False
        # Preserve standalone 4-digit calendar years (1900-2099) and uppercase English 'I'
        if _YEAR_LINE_PATTERN.match(stripped) or stripped == "I":
            return False
        return bool(_PAGE_NUMBER_LINE_PATTERN.match(stripped))

    @classmethod
    def normalize_text(cls, text: str, is_pdf: bool = True) -> str:
        """Clean and normalize extracted document text.

        - Eliminates null bytes and invisible control characters (including soft hyphens).
        - Collapses multiple horizontal spaces/tabs into a single space.
        - Filters isolated page number lines only for PDFs (preserving TXT/MD years & Roman markers).
        - Joins hard line breaks within the same paragraph for PDFs while preserving paragraph breaks.
        - Cleans loose whitespace before punctuation marks.
        """
        if not text:
            return ""

        cleaned = _CONTROL_CHARS_PATTERN.sub("", text)
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = cleaned.encode("utf-8", errors="replace").decode("utf-8")

        raw_lines = cleaned.split("\n")
        filtered_lines: List[str] = []
        for raw_line in raw_lines:
            line = _MULTI_HSPACE_PATTERN.sub(" ", raw_line).strip()
            line = _LOOSE_PUNCTUATION_PATTERN.sub(r"\1", line)
            if not line:
                filtered_lines.append("")
                continue
            if is_pdf and cls.is_page_number_line(line):
                continue
            filtered_lines.append(line)

        if not is_pdf:
            result = "\n".join(filtered_lines)
            result = re.sub(r"\n{3,}", "\n\n", result)
            return result.strip()

        paragraphs: List[str] = []
        current_block: List[str] = []

        for line in filtered_lines:
            if line:
                current_block.append(line)
            else:
                if current_block:
                    paragraphs.append(cls._join_pdf_lines(current_block))
                    current_block = []
        if current_block:
            paragraphs.append(cls._join_pdf_lines(current_block))

        normalized = "\n\n".join(p for p in paragraphs if p.strip())
        return normalized.strip()

    @staticmethod
    def _join_pdf_lines(lines: List[str]) -> str:
        """Join lines of a PDF text block, de-wrapping hyphenated words safely."""
        if not lines:
            return ""
        result = [lines[0]]
        for line in lines[1:]:
            prev_line = result[-1]
            hyphen_match = _HYPHEN_PREV_RE.search(prev_line)
            if hyphen_match and _HYPHEN_NEXT_RE.match(line):
                stem = hyphen_match.group(1).lower()
                if stem in _HYPHEN_COMPOUND_PREFIXES:
                    result[-1] = prev_line + line
                else:
                    result[-1] = prev_line[:-1] + line
            elif _LIST_ITEM_PATTERN.match(line):
                result.append(line)
            else:
                result[-1] = f"{prev_line} {line}"
        joined = "\n".join(result)
        return _LOOSE_PUNCTUATION_PATTERN.sub(r"\1", joined)

    def _decode_text(self, content: bytes) -> str:
        """Decode text with UTF-8 (handling BOM), cp1252 fallback, then lossy UTF-8."""
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", errors="replace")

    def _extract_txt(self, content: bytes) -> List[ExtractedSection]:
        text = self.normalize_text(self._decode_text(content), is_pdf=False)
        if not text:
            raise EmptyDocumentError("Plain text document contains no readable text.")
        return [ExtractedSection(content=text, metadata={"source_type": "txt"})]

    def _extract_markdown(self, content: bytes) -> List[ExtractedSection]:
        text = self.normalize_text(self._decode_text(content), is_pdf=False)
        if not text:
            raise EmptyDocumentError("Markdown document contains no readable text.")
        return [ExtractedSection(content=text, metadata={"source_type": "md"})]

    @staticmethod
    def _canonical_edge_key(line: str) -> str:
        """Normalize a candidate header/footer line by folding numbers to '#'."""
        collapsed = _MULTI_HSPACE_PATTERN.sub(" ", line).strip().lower()
        return re.sub(r"\d+", "#", collapsed)

    @classmethod
    def _strip_repeated_headers_footers(cls, page_texts: List[str]) -> List[str]:
        """Detect and remove repeated running headers/footers across PDF pages."""
        non_empty_indices = [idx for idx, txt in enumerate(page_texts) if txt.strip()]
        if len(non_empty_indices) < 3:
            return page_texts

        min_page_hits = max(3, math.ceil(0.4 * len(non_empty_indices)))
        top_counts: Counter[str] = Counter()
        bottom_counts: Counter[str] = Counter()
        split_pages: list[list[str]] = []

        for page_text in page_texts:
            lines = page_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            split_pages.append(lines)
            non_blank = [
                _MULTI_HSPACE_PATTERN.sub(" ", ln).strip()
                for ln in lines
                if ln.strip()
            ]
            if not non_blank:
                continue
            top_keys = {
                cls._canonical_edge_key(ln)
                for ln in non_blank[:2]
                if 2 <= len(ln) <= 120
            }
            bottom_keys = {
                cls._canonical_edge_key(ln)
                for ln in non_blank[-2:]
                if 2 <= len(ln) <= 120
            }
            for key in top_keys:
                if key:
                    top_counts[key] += 1
            for key in bottom_keys:
                if key:
                    bottom_counts[key] += 1

        repeated_top = {key for key, count in top_counts.items() if count >= min_page_hits}
        repeated_bottom = {
            key for key, count in bottom_counts.items() if count >= min_page_hits
        }
        if not repeated_top and not repeated_bottom:
            return page_texts

        cleaned_pages: List[str] = []
        for lines in split_pages:
            non_blank_positions = [idx for idx, ln in enumerate(lines) if ln.strip()]
            drop_indices: set[int] = set()
            for pos in non_blank_positions[:2]:
                if cls._canonical_edge_key(lines[pos]) in repeated_top:
                    drop_indices.add(pos)
            for pos in non_blank_positions[-2:]:
                if cls._canonical_edge_key(lines[pos]) in repeated_bottom:
                    drop_indices.add(pos)
            kept = [ln for idx, ln in enumerate(lines) if idx not in drop_indices]
            cleaned_pages.append("\n".join(kept))
        return cleaned_pages

    @staticmethod
    def _extract_pdf_outline(reader: pypdf.PdfReader) -> list[dict[str, Any]]:
        """Safely extract document bookmarks/outline entries from a PDF reader."""
        try:
            raw_outline = reader.outline
        except Exception:
            return []

        if not raw_outline:
            return []

        entries: list[dict[str, Any]] = []

        def _walk(nodes: Any, level: int = 0) -> None:
            if level > 4 or len(entries) >= 60:
                return
            if not isinstance(nodes, list):
                return
            for node in nodes:
                if len(entries) >= 60:
                    break
                if isinstance(node, list):
                    _walk(node, level + 1)
                    continue
                title = getattr(node, "title", None)
                if title is None and isinstance(node, dict):
                    title = node.get("/Title")
                clean_title = _MULTI_HSPACE_PATTERN.sub(" ", str(title or "")).strip()
                if not clean_title:
                    continue
                page_num: int | None = None
                try:
                    page_idx = reader.get_destination_page_number(node)
                    if isinstance(page_idx, int) and page_idx >= 0:
                        page_num = page_idx + 1
                except Exception:
                    page_num = None
                entries.append(
                    {
                        "title": clean_title[:160],
                        "page": page_num,
                        "level": level,
                    }
                )

        _walk(raw_outline)
        return entries

    def _extract_pdf_with_metadata(
        self,
        content: bytes,
    ) -> tuple[List[ExtractedSection], dict[str, Any]]:
        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
            if getattr(reader, "is_encrypted", False):
                try:
                    decrypt_result = reader.decrypt("")
                except Exception as exc:
                    raise CorruptedDocumentError(
                        "PDF document is encrypted and cannot be extracted."
                    ) from exc
                if not decrypt_result:
                    raise CorruptedDocumentError(
                        "PDF document is encrypted and cannot be extracted."
                    )

            native_metadata: dict[str, Any] = {}
            pdf_info = getattr(reader, "metadata", None)
            if pdf_info:
                if getattr(pdf_info, "title", None):
                    native_metadata["title"] = str(pdf_info.title).strip()
                if getattr(pdf_info, "author", None):
                    native_metadata["author"] = str(pdf_info.author).strip()

            outline = self._extract_pdf_outline(reader)
            if outline:
                native_metadata["outline"] = outline

            total_pages = len(reader.pages)
            raw_page_texts = [(page.extract_text() or "") for page in reader.pages]
            stripped_pages = self._strip_repeated_headers_footers(raw_page_texts)

            sections: List[ExtractedSection] = []
            for page_idx, page_text in enumerate(stripped_pages):
                clean_text = self.normalize_text(page_text, is_pdf=True)
                if clean_text:
                    sections.append(
                        ExtractedSection(
                            content=clean_text,
                            metadata={
                                "source_type": "pdf",
                                "page_number": page_idx + 1,
                                "total_pages": total_pages,
                            },
                        )
                    )
        except EmptyDocumentError:
            raise
        except CorruptedDocumentError:
            raise
        except Exception as exc:
            raise CorruptedDocumentError(f"Failed to parse PDF document: {exc}") from exc

        if not sections:
            raise EmptyDocumentError(
                "PDF document contains no extractable text (it may be a scanned or image-only PDF)."
            )

        return sections, native_metadata
