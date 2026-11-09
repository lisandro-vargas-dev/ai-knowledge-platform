"""Unit tests for TextExtractor service."""

from __future__ import annotations

import pytest

from app.services.text_extractor import (
    EmptyDocumentError,
    TextExtractor,
    UnsupportedFileTypeError,
)


def _make_sample_pdf(text: str = "Test PDF Page Content") -> bytes:
    """Generate a minimal valid PDF byte stream with text for testing."""
    stream = f"BT /F1 12 Tf 72 712 Td ({text}) Tj ET".encode("latin-1")
    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length " + str(len(stream)).encode("latin-1") + b" >>\nstream\n"
        + stream +
        b"\nendstream\nendobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"0000000266 00000 n \n0000000340 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n417\n%%EOF\n"
    )
    return pdf


class TestTextExtractor:
    """Tests for text extraction across supported file types."""

    def setup_method(self) -> None:
        self.extractor = TextExtractor()

    def test_extract_plain_text(self) -> None:
        content = "Line 1: Hello\r\nLine 2: World".encode("utf-8")
        sections = self.extractor.extract("sample.txt", content)

        assert len(sections) == 1
        assert "Line 1: Hello\nLine 2: World" in sections[0].content
        assert sections[0].metadata["source_type"] == "txt"

    def test_extract_markdown(self) -> None:
        content = "# Title\n\n- Point 1\n- Point 2".encode("utf-8")
        sections = self.extractor.extract("notes.md", content)

        assert len(sections) == 1
        assert "# Title" in sections[0].content
        assert sections[0].metadata["source_type"] == "md"

    def test_extract_pdf(self) -> None:
        pdf_bytes = _make_sample_pdf("Page content extracted successfully")
        sections = self.extractor.extract("manual.pdf", pdf_bytes)

        assert len(sections) == 1
        assert "Page content extracted successfully" in sections[0].content
        assert sections[0].metadata["source_type"] == "pdf"
        assert sections[0].metadata["page_number"] == 1

    def test_unsupported_file_extension_raises_error(self) -> None:
        with pytest.raises(UnsupportedFileTypeError, match="Unsupported file type"):
            self.extractor.extract("program.exe", b"binary content")

        with pytest.raises(UnsupportedFileTypeError, match="Unsupported file type"):
            self.extractor.extract("data.csv", b"a,b,c")

    def test_empty_content_raises_error(self) -> None:
        with pytest.raises(EmptyDocumentError, match="Uploaded file is empty"):
            self.extractor.extract("empty.txt", b"")

    def test_whitespace_only_content_raises_error(self) -> None:
        with pytest.raises(EmptyDocumentError):
            self.extractor.extract("blank.txt", b"   \r\n\t   ")
