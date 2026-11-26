"""Pydantic schemas for RAG (Retrieval-Augmented Generation) queries and responses."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from app.schemas.chat import UsageInfo


class RAGQueryRequest(BaseModel):
    """Incoming request for question answering over workspace documents."""

    model_config = ConfigDict(populate_by_name=True)

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The user question to answer using workspace documents.",
    )
    conversation_id: uuid.UUID | None = Field(
        default=None,
        description="Optional conversation UUID for persistent multi-turn memory.",
    )
    top_k: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum number of context chunks to retrieve.",
    )
    score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("score_threshold", "similarity_threshold"),
        description="Minimum cosine similarity threshold for retrieved chunks.",
    )
    search_mode: Literal["hybrid", "semantic", "lexical"] = Field(
        default="hybrid",
        description="Retrieval mode: 'hybrid' (dense + BM25 RRF), 'semantic', or 'lexical'.",
    )
    model: str | None = Field(
        default=None,
        description="Optional LLM model override. Uses default configured model when omitted.",
    )
    temperature: float | None = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the LLM. Defaults to 0.2 for grounded factual answers.",
    )
    max_tokens: int | None = Field(
        default=1024,
        ge=1,
        le=128_000,
        description="Maximum tokens to generate for the answer.",
    )


class RAGSourceCitation(BaseModel):
    """A single verifiable citation pointing to a retrieved workspace document chunk."""

    chunk_id: uuid.UUID = Field(
        ...,
        description="Unique identifier of the cited document chunk.",
    )
    document_id: uuid.UUID = Field(
        ...,
        description="Identifier of the parent document.",
    )
    document_name: str = Field(
        ...,
        description="Filename or title of the cited document.",
    )
    chunk_index: int = Field(
        ...,
        description="Zero-based index of the chunk within the document.",
    )
    content: str = Field(
        ...,
        description="Text content of the retrieved chunk.",
    )
    similarity_score: float = Field(
        ...,
        description="Normalized relevance or cosine similarity score (0.0 to 1.0).",
    )
    match_type: Literal["hybrid", "semantic", "lexical"] | None = Field(
        default=None,
        description="Retrieval match type indicating which pass(es) matched the chunk.",
    )
    combined_score: float | None = Field(
        default=None,
        description="Combined RRF or retrieval ranking score.",
    )
    dense_score: float | None = Field(
        default=None,
        description="Raw dense vector similarity score when matched semantically.",
    )
    lexical_score: float | None = Field(
        default=None,
        description="Raw BM25 score when matched lexically.",
    )
    dense_rank: int | None = Field(
        default=None,
        description="1-based rank in the dense retrieval list, if present.",
    )
    lexical_rank: int | None = Field(
        default=None,
        description="1-based rank in the lexical BM25 retrieval list, if present.",
    )
    metadata_json: dict[str, Any] | None = Field(
        default=None,
        description="Optional document or chunk metadata.",
    )


class RAGMetrics(BaseModel):
    """Telemetry and performance metrics for a RAG pipeline execution."""

    dense_retrieval_ms: float = Field(
        ..., ge=0.0, description="Dense vector search latency in ms"
    )
    lexical_retrieval_ms: float = Field(
        ..., ge=0.0, description="BM25 lexical search latency in ms"
    )
    rerank_ms: float = Field(
        ..., ge=0.0, description="RRF reciprocal rank fusion latency in ms"
    )
    total_retrieval_ms: float = Field(
        ..., ge=0.0, description="Total retrieval pipeline latency in ms"
    )
    ttft_ms: float = Field(
        ..., ge=0.0, description="Time to first token in ms from stream start"
    )
    llm_generation_ms: float = Field(
        ..., ge=0.0, description="LLM token streaming duration in ms"
    )
    total_duration_ms: float = Field(
        ..., ge=0.0, description="End-to-end request latency in ms"
    )
    prompt_tokens: int = Field(
        ..., ge=0, description="Estimated or actual prompt tokens"
    )
    completion_tokens: int = Field(
        ..., ge=0, description="Generated response tokens count"
    )
    total_tokens: int = Field(
        ..., ge=0, description="Total tokens consumed"
    )
    tokens_per_second: float = Field(
        ..., ge=0.0, description="Generation throughput in tokens/sec"
    )
    chunks_retrieved: int = Field(
        ..., ge=0, description="Number of context chunks injected"
    )
    search_mode: str = Field(
        ..., description="hybrid | semantic | lexical"
    )
    query_type: str = Field(
        default="factual",
        description="Planner classification (factual, composite_multi_part, metadata_or_structure, global_summary_or_compare, conversational_followup)",
    )
    planner_mode: str = Field(
        default="heuristic",
        description="Query planner execution path ('heuristic' or 'llm')",
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Decomposed or rewritten retrieval sub-queries",
    )
    planning_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Query planning and coreference resolution latency in ms",
    )
    candidates_retrieved: int = Field(
        default=0,
        ge=0,
        description="Total unique candidate chunks before second-stage reranking",
    )
    reranked_count: int = Field(
        default=0,
        ge=0,
        description="Candidates surviving relevance floor and second-stage reranking",
    )
    neighbor_expanded_count: int = Field(
        default=0,
        ge=0,
        description="Adjacent neighbor chunks merged into context passages",
    )
    chunk_zero_injected: bool = Field(
        default=False,
        description="True when Chunk #0 Document Sheet was injected by planner rule",
    )
    invalid_citations_stripped: int = Field(
        default=0,
        ge=0,
        description="Count of out-of-range [Source N] markers stripped by citation validator",
    )


class RAGResponse(BaseModel):
    """Response returned by the workspace RAG endpoint."""

    answer: str = Field(
        ...,
        description="The synthesized grounded answer generated by the LLM.",
    )
    sources: list[RAGSourceCitation] = Field(
        default_factory=list,
        description="List of verifiable sources retrieved from workspace documents.",
    )
    model: str = Field(
        ...,
        description="The model name that generated the answer.",
    )
    usage: UsageInfo | None = Field(
        default=None,
        description="Token usage statistics from the LLM completion.",
    )
    context_found: bool = Field(
        ...,
        description="True if relevant document chunks were retrieved, False otherwise.",
    )
    metrics: RAGMetrics | None = Field(
        default=None,
        description="Performance and token telemetry metrics for the RAG pipeline.",
    )
