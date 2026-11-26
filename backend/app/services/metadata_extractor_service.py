"""Automatic document metadata extraction service for Chunk #0 (Ficha del Documento).

Extracts structured metadata (title, authors, organizations, type, date, summary)
from document content using the configured LLM client, with a deterministic
fallback when the LLM is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Settings, get_settings, is_mock_api_key
from app.services.text_chunker import detect_section_heading

logger = logging.getLogger(__name__)

_EXTRACTION_PROMPT = """\
Analiza el siguiente texto extraído de las primeras páginas de un documento y los metadatos nativos del archivo. Extrae la siguiente información en formato JSON estricto (sin markdown, sin bloques de código, solo JSON puro):

{{"title": "Título completo del documento (y subtítulo si existe)", "authors": "Nombres completos con cargos/roles si aparecen, separados por '; '. Ej: 'Jorge López Lafuente (Founder, Jala Group); María García (Editora)'", "organizations_and_mentions": "Instituciones, empresas, programas o entidades relevantes mencionadas, separadas por '; '", "document_type": "Tipo de documento: libro, ensayo, informe técnico, contrato, manual, artículo, tesis, presentación, u otro", "date_or_location": "Año, edición, lugar de publicación o contexto temporal si aparece", "summary": "Síntesis concisa de 2-3 oraciones sobre de qué trata el documento"}}

Metadatos nativos del archivo:
{native_metadata}

Texto extraído de las primeras páginas:
---
{text_sample}
---

Responde SOLO con el objeto JSON, sin explicaciones adicionales."""

# Limit for text sample sent to LLM
MAX_SAMPLE_CHARS = 3500


@dataclass
class DocumentMetadata:
    """Structured metadata extracted from a document."""

    title: str = ""
    authors: str = ""
    organizations_and_mentions: str = ""
    document_type: str = ""
    date_or_location: str = ""
    summary: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "authors": self.authors,
            "organizations_and_mentions": self.organizations_and_mentions,
            "document_type": self.document_type,
            "date_or_location": self.date_or_location,
            "summary": self.summary,
        }


def _clean_first_lines(text: str, max_chars: int = MAX_SAMPLE_CHARS) -> str:
    """Extract and clean the first ~max_chars characters from document text."""
    if not text:
        return ""
    # Take the first max_chars characters, don't break mid-word
    sample = text[:max_chars]
    last_space = sample.rfind(" ", max(0, max_chars - 100))
    if last_space > 0 and len(sample) >= max_chars:
        sample = sample[:last_space]
    return sample.strip()


def _extract_title_from_text(text: str) -> str:
    """Heuristically extract a title from the first non-empty lines of text."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return ""
    # Take the first 1-2 short lines as likely title candidates
    candidates = []
    for line in lines[:3]:
        # Skip very long lines (probably body text)
        if len(line) > 120:
            break
        # Skip lines that look like metadata/page numbers
        if re.match(r"^\d+$", line) or re.match(r"^(page|página)\s+\d+", line, re.IGNORECASE):
            continue
        candidates.append(line)
        if len(line) > 40:
            break
    return " — ".join(candidates) if candidates else lines[0][:100]


def _extract_authors_from_text(text: str) -> str:
    """Heuristically look for author-like patterns in text."""
    lines = text.split("\n")[:15]
    author_patterns = [
        r"(?:autor(?:es)?|author(?:s)?|por|by|written by|escrito por)[:\s]+(.+)",
        r"^([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,4})\s*[•·\-–—]\s*(.+)$",
        r"^([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,4})\s*\((.+?)\)$",
    ]
    for line in lines:
        stripped = line.strip()
        for pattern in author_patterns:
            match = re.search(pattern, stripped, re.IGNORECASE)
            if match:
                return match.group(0).strip()
    return ""


def build_ficha_text(filename: str, metadata: DocumentMetadata) -> str:
    """Build the natural-language Chunk #0 ficha text from extracted metadata."""
    parts = [f"Ficha del documento ({filename}):"]
    if metadata.document_type:
        parts.append(f"Tipo de documento: {metadata.document_type}.")
    if metadata.title:
        parts.append(f"Título: {metadata.title}.")
    if metadata.authors:
        parts.append(f"Autor: {metadata.authors}.")
    if metadata.organizations_and_mentions:
        parts.append(f"Menciones e instituciones clave: {metadata.organizations_and_mentions}.")
    if metadata.date_or_location:
        parts.append(f"Fecha / Contexto: {metadata.date_or_location}.")
    if metadata.summary:
        parts.append(f"Resumen: {metadata.summary}")
    return "\n".join(parts)


def _parse_llm_json_response(response_text: str) -> dict[str, str]:
    """Parse JSON from LLM response, handling markdown code blocks."""
    text = response_text.strip()
    # Remove markdown code block wrappers if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the response
        match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


class MetadataExtractorService:
    """Service for extracting document metadata using LLM with deterministic fallback."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm_client: Any = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_client = llm_client

    def _get_llm_client(self) -> Any:
        """Lazily initialize the LLM client."""
        if self._llm_client is not None:
            return self._llm_client
        # In unit tests without an explicit mock LLM client, use deterministic fallback
        if "PYTEST_CURRENT_TEST" in os.environ:
            return None
        try:
            from app.llm_client import OpenAIClient
            api_key = self._settings.openai_api_key
            if not api_key or is_mock_api_key(api_key):
                return None
            self._llm_client = OpenAIClient(self._settings)
            return self._llm_client
        except Exception:
            logger.debug("Could not initialize LLM client for metadata extraction", exc_info=True)
            return None

    def extract_fallback(
        self,
        filename: str,
        full_text: str,
        native_metadata: dict[str, Any] | None = None,
    ) -> DocumentMetadata:
        """Deterministic fallback extraction without LLM.

        Uses native file metadata and heuristic text analysis.
        """
        native = native_metadata or {}
        text_sample = _clean_first_lines(full_text, MAX_SAMPLE_CHARS)

        title = native.get("title", "") or _extract_title_from_text(text_sample)
        authors = native.get("author", "") or _extract_authors_from_text(text_sample)

        # Infer document type from extension
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        type_map = {"pdf": "documento PDF", "txt": "documento de texto", "md": "documento Markdown"}
        doc_type = type_map.get(ext, "documento")

        # Build a simple summary from first lines
        first_lines = [l.strip() for l in text_sample.split("\n") if l.strip()][:5]
        summary = " ".join(first_lines)[:300] if first_lines else ""

        return DocumentMetadata(
            title=title,
            authors=authors,
            organizations_and_mentions="",
            document_type=doc_type,
            date_or_location="",
            summary=summary,
        )

    async def extract(
        self,
        filename: str,
        full_text: str,
        native_metadata: dict[str, Any] | None = None,
    ) -> DocumentMetadata:
        """Extract metadata using LLM, falling back to deterministic extraction.

        Never raises — always returns a valid DocumentMetadata.
        """
        text_sample = _clean_first_lines(full_text, MAX_SAMPLE_CHARS)
        native = native_metadata or {}

        # Try LLM extraction
        client = self._get_llm_client()
        if client is not None:
            try:
                native_str = json.dumps(native, ensure_ascii=False, default=str) if native else "{}"
                prompt = _EXTRACTION_PROMPT.format(
                    native_metadata=native_str,
                    text_sample=text_sample,
                )
                messages = [
                    {"role": "system", "content": "Eres un asistente experto en análisis documental. Extrae metadatos estructurados de documentos."},
                    {"role": "user", "content": prompt},
                ]
                response = await client.create_chat_completion(
                    messages=messages,
                    temperature=0.1,
                    max_tokens=800,
                )
                response_text = response.choices[0].message.content or ""
                parsed = _parse_llm_json_response(response_text)
                if parsed:
                    return DocumentMetadata(
                        title=parsed.get("title", ""),
                        authors=parsed.get("authors", ""),
                        organizations_and_mentions=parsed.get("organizations_and_mentions", ""),
                        document_type=parsed.get("document_type", ""),
                        date_or_location=parsed.get("date_or_location", ""),
                        summary=parsed.get("summary", ""),
                    )
                logger.warning(
                    "LLM returned unparseable metadata for '%s', using fallback.",
                    filename,
                )
            except Exception:
                logger.warning(
                    "LLM metadata extraction failed for '%s', using fallback.",
                    filename,
                    exc_info=True,
                )

        # Deterministic fallback
        return self.extract_fallback(filename, full_text, native_metadata)
