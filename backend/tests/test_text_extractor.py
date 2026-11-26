"""Unit tests for TextExtractor service."""

from __future__ import annotations

import pytest

from app.services.text_extractor import (
    CorruptedDocumentError,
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

    def test_corrupted_pdf_raises_corrupted_document_error(self) -> None:
        with pytest.raises(CorruptedDocumentError, match="Failed to parse PDF document"):
            self.extractor.extract("broken.pdf", b"%PDF-1.4\n%%corrupted-binary-stream")

    def test_non_utf8_and_nul_bytes_handled_resiliently(self) -> None:
        non_utf8 = b"Header \xff\xfe\x80\x81 resilient body\x00with nul"
        sections = self.extractor.extract("latin_or_bad.txt", non_utf8)
        assert len(sections) == 1
        assert "Header" in sections[0].content
        assert "resilient bodywith nul" in sections[0].content
        assert "\x00" not in sections[0].content

        with pytest.raises(EmptyDocumentError):
            self.extractor.extract("only_nuls.md", b"\x00\x00\x00")

    def test_normalize_text_removes_isolated_page_numbers(self) -> None:
        """Isolated Arabic and Roman page numbers should be filtered out."""
        text = (
            "ii\n\n"
            "La Fabrica Educativa y el Operador\n\n"
            "15\n\n"
            "Jorge Lopez Lafuente\n\n"
            "- 023 -\n\n"
            "– iv –\n\n"
            "Final paragraph content."
        )
        normalized = self.extractor.normalize_text(text, is_pdf=True)
        assert "ii" not in normalized.split()
        assert "15" not in normalized.split()
        assert "023" not in normalized
        assert "iv" not in normalized.split()
        assert "La Fabrica Educativa y el Operador" in normalized
        assert "Jorge Lopez Lafuente" in normalized
        assert "Final paragraph content." in normalized

    def test_normalize_text_joins_hard_line_breaks_and_fixes_punctuation(self) -> None:
        """Hard line breaks within sentences are joined and loose punctuation is corrected."""
        raw_text = (
            "La Fabrica Educativa y el\n"
            "Operador\n"
            "Jorge Lopez Lafuente • Founder , Jala Group\n\n"
            "Primer parrafo con una oracion\n"
            "partida por el ancho de pagina .\n\n"
            "Segundo parrafo independiente ."
        )
        normalized = self.extractor.normalize_text(raw_text, is_pdf=True)
        assert "La Fabrica Educativa y el Operador" in normalized
        assert "Founder, Jala Group" in normalized
        assert "ancho de pagina." in normalized
        assert "Segundo parrafo independiente." in normalized
        # Paragraph break preserved
        assert "\n\n" in normalized
        # Single newline within paragraph was joined
        assert "La Fabrica Educativa y el\nOperador" not in normalized

    def test_extract_pdf_drops_pages_with_only_page_numbers(self) -> None:
        """A page containing solely a page number (e.g. 'ii') yields no empty section."""
        pdf_bytes = _make_sample_pdf("ii")
        with pytest.raises(EmptyDocumentError, match="PDF document contains no extractable text"):
            self.extractor.extract("page_number_only.pdf", pdf_bytes)
