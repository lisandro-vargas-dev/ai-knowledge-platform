"""Text extraction service for TXT, Markdown, and PDF documents."""

from __future__ import annotations

import io
import re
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


# Invisible control characters (ASCII control chars excluding \n, \t, and unicode zero-width chars)
_CONTROL_CHARS_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]"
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

# Bullet / list item markers at line start
_LIST_ITEM_PATTERN = re.compile(r"^(\s*[-*•]|\s*\d+[\.\)])\s+")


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
        """Extract text and metadata sections from raw file bytes.

        Returns a list of ExtractedSection objects (one per page for PDF,
        or one for TXT/MD).
        """
        file_type = self.get_file_type(filename)

        if not content:
            raise EmptyDocumentError("Uploaded file is empty.")

        if file_type == "txt":
            return self._extract_txt(content)
        elif file_type == "md":
            return self._extract_markdown(content)
        elif file_type == "pdf":
            return self._extract_pdf(content)
        else:
            raise UnsupportedFileTypeError(f"Unsupported file type: {file_type}")

    @classmethod
    def is_page_number_line(cls, line: str) -> bool:
        """Check if a line contains solely an isolated page number."""
        stripped = line.strip()
        if not stripped:
            return False
        return bool(_PAGE_NUMBER_LINE_PATTERN.match(stripped))

    @classmethod
    def normalize_text(cls, text: str, is_pdf: bool = True) -> str:
        """Clean and normalize extracted document text.

        - Eliminates null bytes and invisible control characters.
        - Collapses multiple horizontal spaces/tabs into a single space.
        - Filters out isolated page number lines (Roman and Arabic numerals).
        - Joins hard line breaks within the same paragraph for PDFs while preserving real paragraph breaks.
        - Cleans loose whitespace before punctuation marks (e.g. 'Founder , Jala' -> 'Founder, Jala').
        """
        if not text:
            return ""

        # Remove control characters, invisible chars, and normalize newlines
        cleaned = _CONTROL_CHARS_PATTERN.sub("", text)
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = cleaned.encode("utf-8", errors="replace").decode("utf-8")

        # Split into lines for line-level filtering and whitespace collapsing
        raw_lines = cleaned.split("\n")
        filtered_lines: List[str] = []
        for raw_line in raw_lines:
            line = _MULTI_HSPACE_PATTERN.sub(" ", raw_line).strip()
            line = _LOOSE_PUNCTUATION_PATTERN.sub(r"\1", line)
            if not line:
                filtered_lines.append("")
                continue
            if cls.is_page_number_line(line):
                # Discard isolated page number line
                continue
            filtered_lines.append(line)

        if not is_pdf:
            # For TXT/MD, preserve line breaks while collapsing excessive blank lines
            result = "\n".join(filtered_lines)
            result = re.sub(r"\n{3,}", "\n\n", result)
            return result.strip()

        # For PDFs: group lines into paragraph blocks separated by empty lines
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
        """Join lines of a PDF text block, preserving bullet/list item breaks."""
        if not lines:
            return ""
        result = [lines[0]]
        for line in lines[1:]:
            prev_line = result[-1]
            # Word hyphenation at line end (e.g. 'transfor-' and 'mación')
            if re.search(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]-$", prev_line) and re.match(r"^[a-záéíóúñ]", line):
                result[-1] = prev_line[:-1] + line
            elif _LIST_ITEM_PATTERN.match(line):
                result.append(line)
            else:
                result[-1] = f"{prev_line} {line}"
        joined = "\n".join(result)
        return _LOOSE_PUNCTUATION_PATTERN.sub(r"\1", joined)

    @classmethod
    def _sanitize_text(cls, text: str) -> str:
        """Normalize line endings, strip NUL bytes, and sanitize invalid surrogates."""
        return cls.normalize_text(text, is_pdf=False)

    def _decode_text(self, content: bytes) -> str:
        """Decode text with UTF-8, falling back to resilient replacement decoding."""
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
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

    def _extract_pdf(self, content: bytes) -> List[ExtractedSection]:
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

            total_pages = len(reader.pages)
            sections: List[ExtractedSection] = []
            for page_idx, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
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
            raise EmptyDocumentError("PDF document contains no extractable text.")

        return sections
