"""Unit tests for TextExtractor service."""

from __future__ import annotations

import io
import pytest
import pypdf
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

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


def _make_multipage_pdf(
    pages_lines: list[list[str]],
    *,
    title: str | None = None,
    author: str | None = None,
    outline_items: list[tuple[str, int]] | None = None,
) -> bytes:
    """Generate a valid multi-page PDF with Helvetica Type1 font, metadata, and bookmarks."""
    writer = pypdf.PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )

    for lines in pages_lines:
        page = writer.add_blank_page(width=612, height=792)
        ops = ["BT", "/F1 12 Tf", "72 740 Td", "14 TL"]
        for idx, ln in enumerate(lines):
            escaped = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if idx == 0:
                ops.append(f"({escaped}) Tj")
            else:
                ops.append(f"T* ({escaped}) Tj")
        ops.append("ET")
        stream_obj = DecodedStreamObject()
        stream_obj.set_data("\n".join(ops).encode("latin-1", errors="replace"))
        stream_ref = writer._add_object(stream_obj)
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Contents")] = stream_ref
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )

    meta: dict[str, str] = {}
    if title:
        meta["/Title"] = title
    if author:
        meta["/Author"] = author
    if meta:
        writer.add_metadata(meta)

    if outline_items:
        for bm_title, page_index in outline_items:
            writer.add_outline_item(bm_title, page_index)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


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

    def test_extract_txt_and_md_preserve_years_and_roman_numerals(self) -> None:
        md = (
            "# Parte I\n\n2024\n\nI\n\nIV\n\nContenido de historia del ano 2001."
        ).encode("utf-8")
        sections = self.extractor.extract("chronology.md", md)
        content = sections[0].content
        assert "2024" in content
        assert "\nI\n" in content
        assert "\nIV\n" in content
        assert "2001" in content

    def test_extract_cp1252_spanish_text_without_replacement_chars(self) -> None:
        raw = "Educación productiva y diseño en Cochabamba — año 2024".encode("cp1252")
        sections = self.extractor.extract("cp1252.txt", raw)
        assert "Educación productiva y diseño" in sections[0].content
        assert "año 2024" in sections[0].content
        assert "\ufffd" not in sections[0].content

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

    def test_image_only_zero_text_pdf_raises_clear_empty_document_error(self) -> None:
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buf = io.BytesIO()
        writer.write(buf)
        with pytest.raises(EmptyDocumentError, match="scanned or image-only PDF"):
            self.extractor.extract("scanned.pdf", buf.getvalue())

    def test_non_utf8_and_nul_bytes_handled_resiliently(self) -> None:
        non_utf8 = b"Header \xff\xfe\x80\x81 resilient body\x00with nul"
        sections = self.extractor.extract("latin_or_bad.txt", non_utf8)
        assert len(sections) == 1
        assert "Header" in sections[0].content
        assert "resilient bodywith nul" in sections[0].content
        assert "\x00" not in sections[0].content

        with pytest.raises(EmptyDocumentError):
            self.extractor.extract("only_nuls.md", b"\x00\x00\x00")

    def test_normalize_text_removes_isolated_page_numbers_but_keeps_years(self) -> None:
        """Isolated Arabic and Roman page numbers should be filtered out, preserving years."""
        text = (
            "ii\n\n"
            "La Fabrica Educativa y el Operador\n\n"
            "15\n\n"
            "2024\n\n"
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
        assert "2024" in normalized.split()
        assert "La Fabrica Educativa y el Operador" in normalized
        assert "Jorge Lopez Lafuente" in normalized
        assert "Final paragraph content." in normalized

    def test_normalize_text_joins_hyphenated_wraps_without_breaking_compounds(self) -> None:
        """Hyphenated line wraps (including uppercase & soft hyphens) join cleanly."""
        raw_text = (
            "La TRANSFOR-\n"
            "MACION digital y edu-\n"
            "cacion de alto impacto con self-\n"
            "attention y micro\u00adservicios."
        )
        normalized = self.extractor.normalize_text(raw_text, is_pdf=True)
        assert "TRANSFORMACION" in normalized
        assert "educacion" in normalized
        assert "self-attention" in normalized
        assert "microservicios." in normalized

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
        assert "\n\n" in normalized
        assert "La Fabrica Educativa y el\nOperador" not in normalized

    def test_extract_pdf_drops_pages_with_only_page_numbers(self) -> None:
        """A page containing solely a page number (e.g. 'ii') yields no empty section."""
        pdf_bytes = _make_sample_pdf("ii")
        with pytest.raises(EmptyDocumentError, match="PDF document contains no extractable text"):
            self.extractor.extract("page_number_only.pdf", pdf_bytes)

    def test_single_pass_pdf_strips_repeated_headers_footers_and_extracts_outline(self) -> None:
        """Multi-page PDF extraction removes running headers/footers and captures bookmarks."""
        pages = [
            [
                "La Fabrica Educativa - Running Header",
                "Portada del libro",
                "Pagina 1",
            ],
            [
                "La Fabrica Educativa - Running Header",
                "Prologo: Contexto historico",
                "Pagina 2",
            ],
            [
                "La Fabrica Educativa - Running Header",
                "Capitulo 1: Fundamentos del modelo educativo",
                "Pagina 3",
            ],
            [
                "La Fabrica Educativa - Running Header",
                "Capitulo 2: Aplicacion practica en software",
                "Pagina 4",
            ],
        ]
        pdf_bytes = _make_multipage_pdf(
            pages,
            title="La Fabrica Educativa",
            author="Jorge Lopez Lafuente",
            outline_items=[
                ("Prologo", 1),
                ("Capitulo 1: Fundamentos", 2),
                ("Capitulo 2: Aplicacion", 3),
            ],
        )

        file_type, sections, native_meta = self.extractor.extract_document_data(
            "libro.pdf", pdf_bytes
        )
        assert file_type == "pdf"
        assert len(sections) == 4
        for sec in sections:
            assert "Running Header" not in sec.content
            assert "Pagina" not in sec.content

        assert native_meta["title"] == "La Fabrica Educativa"
        assert native_meta["author"] == "Jorge Lopez Lafuente"
        assert len(native_meta["outline"]) == 3
        assert native_meta["outline"][1]["title"] == "Capitulo 1: Fundamentos"
        assert native_meta["outline"][1]["page"] == 3
