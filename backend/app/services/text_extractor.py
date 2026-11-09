"""Text extraction service for TXT, Markdown, and PDF documents."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List

import pypdf


class UnsupportedFileTypeError(Exception):
    """Raised when an uploaded file extension is not supported."""


class EmptyDocumentError(Exception):
    """Raised when an uploaded file contains no text content."""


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

    def _decode_text(self, content: bytes) -> str:
        """Decode text with UTF-8, falling back to latin-1."""
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="replace")

    def _extract_txt(self, content: bytes) -> List[ExtractedSection]:
        text = self._decode_text(content).replace("\r\n", "\n").strip()
        if not text:
            raise EmptyDocumentError("Plain text document contains no readable text.")
        return [ExtractedSection(content=text, metadata={"source_type": "txt"})]

    def _extract_markdown(self, content: bytes) -> List[ExtractedSection]:
        text = self._decode_text(content).replace("\r\n", "\n").strip()
        if not text:
            raise EmptyDocumentError("Markdown document contains no readable text.")
        return [ExtractedSection(content=text, metadata={"source_type": "md"})]

    def _extract_pdf(self, content: bytes) -> List[ExtractedSection]:
        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise ValueError(f"Failed to parse PDF document: {exc}") from exc

        sections: List[ExtractedSection] = []
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            clean_text = page_text.replace("\r\n", "\n").strip()
            if clean_text:
                sections.append(
                    ExtractedSection(
                        content=clean_text,
                        metadata={
                            "source_type": "pdf",
                            "page_number": page_idx + 1,
                            "total_pages": len(reader.pages),
                        },
                    )
                )

        if not sections:
            raise EmptyDocumentError("PDF document contains no extractable text.")

        return sections
