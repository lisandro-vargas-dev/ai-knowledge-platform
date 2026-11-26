"""Application configuration loaded from environment variables.

Uses pydantic-settings for typed, validated configuration.
All LLM provider settings are read from environment variables
or a .env file, never hard-coded.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings

SCHEMA_EMBEDDING_DIMENSIONS = 1536
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
_INSECURE_JWT_SECRETS = frozenset(
    {
        "dev-insecure-secret-key-change-in-prod-0987654321",
        "prod-insecure-secret-replace-in-env-file",
        "changeme",
        "change-me",
        "secret",
        "insecure",
    }
)


class Settings(BaseSettings):
    """Application settings sourced from environment variables."""

    # --- General ---
    app_name: str = "AI Knowledge Platform Backend"
    app_version: str = Field(
        default="1.0.0",
        description="Application semantic version.",
    )
    environment: str = Field(
        default="development",
        description="Deployment environment name (e.g., development, production).",
    )
    debug: bool = False
    cors_origins: list[str] = Field(
        default=["http://localhost:5173", "http://127.0.0.1:5173"],
        description="Allowed origins for CORS requests.",
    )

    # --- Database ---
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/ai_knowledge_platform",
        description="Async database connection URL.",
    )

    # --- LLM provider ---
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Required for real provider calls.",
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="Default model identifier sent to OpenAI.",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Base URL for the OpenAI-compatible API.",
    )
    openai_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="HTTP timeout in seconds for provider requests.",
    )
    openai_max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum automatic retries on transient errors.",
    )
    openai_max_tokens: int = Field(
        default=1024,
        ge=1,
        le=128_000,
        description="Default max_tokens sent to the provider.",
    )
    openai_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature.",
    )

    # --- Embeddings ---
    embedding_provider: Literal["auto", "openai", "mock"] = Field(
        default="auto",
        description="Embedding execution mode ('auto' uses mock when OPENAI_API_KEY is mock).",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Default model identifier for embeddings.",
    )
    embedding_dimensions: int = Field(
        default=SCHEMA_EMBEDDING_DIMENSIONS,
        ge=1,
        description=(
            "Dimensionality of generated vector embeddings. Must match the "
            "database schema dimension (1536); changing EMBEDDING_DIMENSIONS "
            "requires a corresponding Alembic schema migration."
        ),
    )
    embedding_send_dimensions: bool = Field(
        default=True,
        description="Send explicit dimensions parameter to the embeddings endpoint.",
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=512,
        description="Maximum number of chunk texts sent per embeddings API call.",
    )

    # --- Conversation Memory ---
    chat_memory_window_size: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of recent conversation messages included in multi-turn RAG prompts.",
    )
    chat_memory_max_tokens: int = Field(
        default=2000,
        ge=1,
        validation_alias=AliasChoices("chat_memory_max_tokens", "CHAT_MEMORY_MAX_TOKENS"),
        description="Maximum estimated token budget allocated to historical conversation messages in multi-turn RAG prompts.",
    )

    # --- Hybrid Search & Reciprocal Rank Fusion ---
    hybrid_search_enabled: bool = Field(
        default=True,
        description="Enable hybrid retrieval combining dense vector search and BM25 lexical search.",
    )
    hybrid_search_default_mode: Literal["hybrid", "semantic", "lexical"] = Field(
        default="hybrid",
        description="Default search mode ('hybrid', 'semantic', or 'lexical').",
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description="Smoothing constant k for Reciprocal Rank Fusion (RRF).",
    )
    dense_weight: float = Field(
        default=0.7,
        ge=0.0,
        description="Weight for dense vector search rankings in RRF.",
    )
    lexical_weight: float = Field(
        default=0.3,
        ge=0.0,
        description="Weight for lexical BM25 search rankings in RRF.",
    )

    # --- OP RAG Query Planning, Reranking & Context Budgeting ---
    rag_llm_planner_mode: Literal["auto", "always", "off"] = Field(
        default="auto",
        description="Query planner mode: 'auto' (selective LLM for complex queries), 'always', or 'off'.",
    )
    rag_planner_timeout_seconds: float = Field(
        default=3.0,
        ge=0.5,
        le=30.0,
        description="Maximum timeout in seconds for the optional LLM query planner.",
    )
    rag_llm_reranker_enabled: bool = Field(
        default=False,
        description="Enable optional second-stage LLM listwise reranking over top local candidates.",
    )
    rag_min_dense_similarity: float = Field(
        default=0.22,
        ge=0.0,
        le=1.0,
        description="Calibrated dense cosine similarity relevance floor (active outside mock mode).",
    )
    rag_min_lexical_score: float = Field(
        default=0.40,
        ge=0.0,
        description="Calibrated BM25 lexical score relevance floor (active outside mock mode).",
    )
    rag_max_context_tokens: int = Field(
        default=6000,
        ge=256,
        le=128_000,
        description="Maximum estimated token budget allocated to retrieved context passages.",
    )
    rag_neighbor_expand_top_n: int = Field(
        default=4,
        ge=0,
        le=20,
        description="Maximum number of top retrieved body chunks expanded with ±1 neighbor chunks.",
    )

    # --- Security / JWT & Multi-Tenancy ---
    jwt_secret_key: str = Field(
        default="dev-insecure-secret-key-change-in-prod-0987654321",
        min_length=16,
        description="HMAC secret key for signing JWT access tokens. Override in production.",
    )
    jwt_algorithm: str = Field(
        default="HS256",
        description="JWT signing algorithm (HS256).",
    )
    jwt_access_token_expire_minutes: int = Field(
        default=1440,
        ge=1,
        description="Lifetime in minutes for issued JWT access tokens (default 24h).",
    )
    allow_legacy_unowned_access: bool = Field(
        default=False,
        description=(
            "Allow non-admin users to read legacy resources with owner_id IS NULL. "
            "Disabled by default for strict tenant isolation."
        ),
    )

    @field_validator("embedding_dimensions")
    @classmethod
    def validate_embedding_dimensions(cls, value: int) -> int:
        """Ensure configured dimensions match the database vector column schema."""
        if value != SCHEMA_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS must be {SCHEMA_EMBEDDING_DIMENSIONS} to match "
                "the database schema. Changing EMBEDDING_DIMENSIONS requires an "
                "Alembic schema migration."
            )
        return value

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Reject empty, short, or known insecure JWT secrets when ENVIRONMENT=production."""
        if self.environment.strip().lower() == "production":
            secret = self.jwt_secret_key.strip()
            lowered = secret.lower()
            if (
                len(secret) < 32
                or lowered in _INSECURE_JWT_SECRETS
                or "insecure" in lowered
                or "change-in-prod" in lowered
                or "replace-in-env" in lowered
            ):
                raise ValueError(
                    "JWT_SECRET_KEY must be set to a strong non-default secret of at least "
                    "32 characters when ENVIRONMENT=production."
                )
        return self

    model_config = {
        "env_file": (
            str(_REPO_ROOT / ".env"),
            str(_BACKEND_DIR / ".env"),
            ".env",
            "backend/.env",
        ),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()


def is_mock_api_key(api_key: str | None) -> bool:
    """Return True when the configured API key enables local deterministic mock mode."""
    if not api_key:
        return False
    normalized = api_key.strip().lower()
    return normalized == "mock" or normalized.startswith("mock-")
