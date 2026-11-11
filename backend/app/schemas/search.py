"""Schemas for vector similarity search."""

from __future__ import annotations

import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class VectorSearchRequest(BaseModel):
    """Request payload for vector similarity search."""

    query: str = Field(
        ...,
        min_length=1,
        description="The search query text to embed and search.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of similar chunks to retrieve.",
    )
    score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum similarity/relevance score required for matching chunks.",
    )
    search_mode: Literal["hybrid", "semantic", "lexical"] = Field(
        default="hybrid",
        description="Retrieval strategy: 'hybrid' (dense + BM25 RRF), 'semantic', or 'lexical'.",
    )


class VectorSearchResultItem(BaseModel):
    """An individual search match representing a retrieved chunk."""

    chunk_id: uuid.UUID = Field(
        ...,
        description="Unique identifier of the chunk.",
    )
    document_id: uuid.UUID = Field(
        ...,
        description="Unique identifier of the parent document.",
    )
    document_name: str = Field(
        ...,
        description="Filename or title of the parent document.",
    )
    content: str = Field(
        ...,
        description="Text content of the retrieved chunk.",
    )
    similarity_score: float = Field(
        ...,
        description="Normalized relevance or cosine similarity score (0.0 to 1.0).",
    )
    chunk_index: int = Field(
        ...,
        description="Positional index of the chunk in the document.",
    )
    match_type: Optional[Literal["hybrid", "semantic", "lexical"]] = Field(
        default=None,
        description="Retrieval match type indicating which pass(es) matched the chunk.",
    )
    combined_score: Optional[float] = Field(
        default=None,
        description="Combined RRF or retrieval ranking score.",
    )
    dense_score: Optional[float] = Field(
        default=None,
        description="Raw dense vector similarity score when matched semantically.",
    )
    lexical_score: Optional[float] = Field(
        default=None,
        description="Raw BM25 score when matched lexically.",
    )
    dense_rank: Optional[int] = Field(
        default=None,
        description="1-based rank in the dense retrieval list, if present.",
    )
    lexical_rank: Optional[int] = Field(
        default=None,
        description="1-based rank in the lexical BM25 retrieval list, if present.",
    )
    metadata_json: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional metadata associated with the chunk.",
    )


class VectorSearchResponse(BaseModel):
    """Response payload for vector similarity search."""

    workspace_id: uuid.UUID = Field(
        ...,
        description="Workspace ID where the search was executed.",
    )
    query: str = Field(
        ...,
        description="Original query text searched.",
    )
    search_mode: Literal["hybrid", "semantic", "lexical"] = Field(
        default="hybrid",
        description="Search mode executed for this response.",
    )
    results: list[VectorSearchResultItem] = Field(
        default_factory=list,
        description="Ranked list of similar chunks.",
    )
    total_results: int = Field(
        ...,
        description="Total number of results returned.",
    )
