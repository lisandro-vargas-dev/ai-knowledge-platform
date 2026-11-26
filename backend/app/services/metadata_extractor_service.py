"""Automatic document metadata extraction service for Chunk #0 (Ficha del Documento).

Extracts structured metadata (title, authors, organizations, type, date, summary,
and structural table of contents) from document content using the configured LLM
client, with a deterministic fallback when the LLM is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from app.config import Settings, get_settings, is_mock_api_key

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
MAX_TOC_ENTRIES = 25

_PLACEHOLDER_METADATA = frozenset(
    {
        "untitled",
        "unknown",
        "admin",
        "administrator",
        "user",
        "author",
        "microsoft word",
        "libreoffice",
        "openoffice",
        "writer",
        "latex",
        "pdf",
        "none",
        "n/a",
        "null",
        "document",
        "sin titulo",
        "sin título",
    }
)

_EXPLICIT_AUTHOR_RE = re.compile(
    r"^(?:autor(?:es)?|author(?:s)?|written\s+by|escrito\s+por)\b\s*[:\-–—]?\s*(.+)$",
    re.IGNORECASE,
)
_BYLINE_PREFIX_RE = re.compile(
    r"^(?:por|by)\b\s+([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+){1,4})(?:\s*[•·\-–—,(].*)?$",
    re.IGNORECASE,
)
_NAME_ROLE_BULLET_RE = re.compile(
    r"^([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+){1,4})\s*[•·\-–—]\s*(.+)$"
)
_NAME_ROLE_PAREN_RE = re.compile(
    r"^([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+){1,4})\s*\((.+?)\)$"
)


@dataclass
class DocumentMetadata:
    """Structured metadata extracted from a document."""

    title: str = ""
    authors: str = ""
    organizations_and_mentions: str = ""
    document_type: str = ""
    date_or_location: str = ""
    summary: str = ""
    table_of_contents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "authors": self.authors,
            "organizations_and_mentions": self.organizations_and_mentions,
            "document_type": self.document_type,
            "date_or_location": self.date_or_location,
            "summary": self.summary,
            "table_of_contents": list(self.table_of_contents),
        }


def _clean_native_value(value: Any) -> str:
    """Clean PDF native metadata field and discard generic placeholder strings."""
    if value is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_METADATA or lowered.startswith("microsoft word"):
        return ""
    if sum(1 for ch in cleaned if ch.isalpha()) < 2:
        return ""
    return cleaned


def _clean_first_lines(text: str, max_chars: int = MAX_SAMPLE_CHARS) -> str:
    """Extract and clean the first ~max_chars characters from document text."""
    if not text:
        return ""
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
    candidates = []
    for line in lines[:3]:
        if len(line) > 120:
            break
        if re.match(r"^\d+$", line) or re.match(r"^(page|página)\s+\d+", line, re.IGNORECASE):
            continue
        candidates.append(line)
        if len(line) > 40:
            break
    return " — ".join(candidates) if candidates else lines[0][:100]


def _extract_authors_from_text(text: str) -> str:
    """Heuristically extract author lines using anchored, word-bounded patterns."""
    lines = text.split("\n")[:40]
    for line in lines:
        stripped = line.strip()
        if not stripped or len(stripped) > 140:
            continue
        for pattern in (
            _EXPLICIT_AUTHOR_RE,
            _BYLINE_PREFIX_RE,
            _NAME_ROLE_BULLET_RE,
            _NAME_ROLE_PAREN_RE,
        ):
            match = pattern.match(stripped)
            if match:
                return stripped
    return ""


def _build_table_of_contents(
    native_metadata: dict[str, Any],
    structural_headings: Sequence[str] | None = None,
    max_entries: int = MAX_TOC_ENTRIES,
) -> list[str]:
    """Assemble a clean, deduplicated Table of Contents from PDF outline and headings."""
    entries: list[str] = []
    seen: set[str] = set()

    raw_outline = native_metadata.get("outline") or []
    if isinstance(raw_outline, list):
        for item in raw_outline:
            if len(entries) >= max_entries:
                break
            if isinstance(item, dict):
                title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
                page = item.get("page")
                if not title:
                    continue
                label = f"{title} (p. {page})" if isinstance(page, int) and page > 0 else title
            else:
                title = re.sub(r"\s+", " ", str(item)).strip()
                if not title:
                    continue
                label = title
            key = title.lower()
            if key not in seen:
                seen.add(key)
                entries.append(label[:160])

    if structural_headings:
        for heading in structural_headings:
            if len(entries) >= max_entries:
                break
            clean_heading = re.sub(r"\s+", " ", str(heading)).strip()
            if not clean_heading:
                continue
            key = clean_heading.lower()
            if key not in seen:
                seen.add(key)
                entries.append(clean_heading[:160])

    return entries


def build_ficha_text(filename: str, metadata: DocumentMetadata) -> str:
    """Build bilingual-indexed natural-language Chunk #0 text from extracted metadata."""
    parts = [
        f"Document Sheet (Title / Author / Table of Contents) | Ficha del documento ({filename}):"
    ]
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
    if metadata.table_of_contents:
        toc_joined = " | ".join(metadata.table_of_contents)
        parts.append(f"Índice / Table of Contents: {toc_joined}.")
    if metadata.summary:
        parts.append(f"Resumen: {metadata.summary}")
    return "\n".join(parts)


def _parse_llm_json_response(response_text: str) -> dict[str, Any]:
    """Parse JSON from LLM response, handling markdown code blocks."""
    text = response_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                return parsed if isinstance(parsed, dict) else {}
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
        self._owns_llm_client = False

    def _get_llm_client(self) -> Any:
        """Lazily initialize the LLM client when not injected externally."""
        if self._llm_client is not None:
            return self._llm_client
        if "PYTEST_CURRENT_TEST" in os.environ:
            return None
        try:
            from app.llm_client import OpenAIClient

            api_key = self._settings.openai_api_key
            if not api_key or is_mock_api_key(api_key):
                return None
            self._llm_client = OpenAIClient(self._settings)
            self._owns_llm_client = True
            return self._llm_client
        except Exception:
            logger.debug("Could not initialize LLM client for metadata extraction", exc_info=True)
            return None

    async def close(self) -> None:
        """Close any lazily created OpenAI client owned by this service."""
        if self._owns_llm_client and self._llm_client is not None:
            close_fn = getattr(self._llm_client, "close", None)
            if callable(close_fn):
                await close_fn()
            self._llm_client = None
            self._owns_llm_client = False

    def extract_fallback(
        self,
        filename: str,
        full_text: str,
        native_metadata: dict[str, Any] | None = None,
        structural_headings: Sequence[str] | None = None,
    ) -> DocumentMetadata:
        """Deterministic fallback extraction without LLM."""
        native = native_metadata or {}
        text_sample = _clean_first_lines(full_text, MAX_SAMPLE_CHARS)

        native_title = _clean_native_value(native.get("title"))
        native_author = _clean_native_value(native.get("author"))
        title = native_title or _extract_title_from_text(text_sample)
        authors = native_author or _extract_authors_from_text(text_sample)

        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        type_map = {"pdf": "documento PDF", "txt": "documento de texto", "md": "documento Markdown"}
        doc_type = type_map.get(ext, "documento")

        first_lines = [line.strip() for line in text_sample.split("\n") if line.strip()][:5]
        summary = " ".join(first_lines)[:300] if first_lines else ""
        toc = _build_table_of_contents(native, structural_headings)

        return DocumentMetadata(
            title=title,
            authors=authors,
            organizations_and_mentions="",
            document_type=doc_type,
            date_or_location="",
            summary=summary,
            table_of_contents=toc,
        )

    async def extract(
        self,
        filename: str,
        full_text: str,
        native_metadata: dict[str, Any] | None = None,
        structural_headings: Sequence[str] | None = None,
    ) -> DocumentMetadata:
        """Extract metadata using LLM, falling back to deterministic extraction.

        Never raises — always returns a valid DocumentMetadata.
        """
        text_sample = _clean_first_lines(full_text, MAX_SAMPLE_CHARS)
        native = native_metadata or {}
        toc = _build_table_of_contents(native, structural_headings)

        client = self._get_llm_client()
        if client is not None:
            try:
                sanitized_native = {
                    k: v
                    for k, v in (
                        ("title", _clean_native_value(native.get("title"))),
                        ("author", _clean_native_value(native.get("author"))),
                    )
                    if v
                }
                native_str = (
                    json.dumps(sanitized_native, ensure_ascii=False, default=str)
                    if sanitized_native
                    else "{}"
                )
                prompt = _EXTRACTION_PROMPT.format(
                    native_metadata=native_str,
                    text_sample=text_sample,
                )
                messages = [
                    {
                        "role": "system",
                        "content": "Eres un asistente experto en análisis documental. Extrae metadatos estructurados de documentos.",
                    },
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
                        title=str(parsed.get("title", "")),
                        authors=str(parsed.get("authors", "")),
                        organizations_and_mentions=str(
                            parsed.get("organizations_and_mentions", "")
                        ),
                        document_type=str(parsed.get("document_type", "")),
                        date_or_location=str(parsed.get("date_or_location", "")),
                        summary=str(parsed.get("summary", "")),
                        table_of_contents=toc,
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

        return self.extract_fallback(
            filename,
            full_text,
            native_metadata,
            structural_headings=structural_headings,
        )
