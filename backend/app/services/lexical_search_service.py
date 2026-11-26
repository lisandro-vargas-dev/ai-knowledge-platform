"""Database-agnostic BM25 lexical search service for document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from app.models.document_chunk import DocumentChunk

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]|_")


class LexicalSearchService:
    """In-memory Okapi BM25 ranker over retrieved workspace DocumentChunk rows."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        stopwords: Iterable[str] | None = None,
    ) -> None:
        if k1 < 0:
            raise ValueError("BM25 k1 parameter must be non-negative.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("BM25 b parameter must be between 0.0 and 1.0.")
        self.k1 = k1
        self.b = b
        self.stopwords: frozenset[str] = (
            DEFAULT_STOPWORDS if stopwords is None else frozenset(stopwords)
        )

    def tokenize(self, text: str) -> list[str]:
        """Lowercase, strip punctuation, tokenize on whitespace, and filter stopwords."""
        if not text or not text.strip():
            return []
        cleaned = _PUNCTUATION_PATTERN.sub(" ", text.lower())
        return [
            token
            for token in cleaned.split()
            if token and token not in self.stopwords
        ]

    @classmethod
    def build_searchable_text(
        cls,
        chunk: DocumentChunk,
        filename: str | None = None,
    ) -> str:
        """Build contextual search text for lexical indexing.

        Prepends:
        `Documento: {filename} | Título: {title} | Autor: {authors} | Sección: {section}\n\n{chunk_text}`
        if contextual metadata is present, or returns chunk.content as-is.
        """
        content = chunk.content or ""
        meta = chunk.metadata_json or {}

        doc_filename = (
            filename
            or meta.get("filename")
            or getattr(getattr(chunk, "document", None), "filename", None)
        )
        title = meta.get("title") or meta.get("document_title")
        authors = meta.get("authors") or meta.get("document_authors")
        section = meta.get("section_heading") or meta.get("section")

        parts: list[str] = []
        if doc_filename:
            parts.append(f"Documento: {doc_filename}")
        if title:
            parts.append(f"Título: {title}")
        if authors:
            parts.append(f"Autor: {authors}")
        if section:
            parts.append(f"Sección: {section}")

        if parts:
            header = " | ".join(parts)
            if not content.startswith(header):
                return f"{header}\n\n{content}"
        return content

    def rank_chunks(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int = 10,
        doc_names: dict[Any, str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Score and rank matching chunks using Okapi BM25 descending by score."""
        if top_k <= 0 or not chunks:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        tokenized_docs: list[list[str]] = [
            self.tokenize(
                self.build_searchable_text(
                    chunk,
                    doc_names.get(chunk.document_id) if doc_names else None,
                )
            )
            for chunk in chunks
        ]
        num_docs = len(chunks)
        total_length = sum(len(tokens) for tokens in tokenized_docs)
        if total_length == 0:
            return []
        avgdl = total_length / num_docs

        doc_term_freqs: list[Counter[str]] = [Counter(tokens) for tokens in tokenized_docs]
        doc_freqs: Counter[str] = Counter()
        for tf_counter in doc_term_freqs:
            for term in tf_counter:
                doc_freqs[term] += 1

        idf_cache: dict[str, float] = {}
        for term in set(query_tokens):
            n_qi = doc_freqs.get(term, 0)
            if n_qi > 0:
                idf_cache[term] = math.log(((num_docs - n_qi + 0.5) / (n_qi + 0.5)) + 1.0)

        if not idf_cache:
            return []

        scored_chunks: list[tuple[DocumentChunk, float]] = []
        for chunk, tokens, tf_counter in zip(chunks, tokenized_docs, doc_term_freqs):
            doc_len = len(tokens)
            if doc_len == 0:
                continue

            length_norm = 1.0 - self.b + self.b * (doc_len / avgdl)
            score = 0.0
            for term in query_tokens:
                idf = idf_cache.get(term)
                if idf is None:
                    continue
                tf = tf_counter.get(term, 0)
                if tf == 0:
                    continue
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * length_norm
                score += idf * (numerator / denominator)

            if score > 0.0:
                scored_chunks.append((chunk, score))

        scored_chunks.sort(
            key=lambda item: (
                -item[1],
                getattr(item[0], "chunk_index", 0)
                if getattr(item[0], "chunk_index", None) is not None
                else 0,
                str(getattr(item[0], "id", "")),
            )
        )
        return scored_chunks[:top_k]
