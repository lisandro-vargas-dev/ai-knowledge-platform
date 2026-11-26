"""Unit tests for app.config."""

import pytest
from pydantic import ValidationError

from app.config import SCHEMA_EMBEDDING_DIMENSIONS, Settings


class TestSettings:
    """Test configuration loading from environment variables."""

    def test_defaults(self) -> None:
        """Settings should have sensible defaults when no env vars are set."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
        )
        assert settings.openai_api_key == ""
        assert settings.openai_model == "gpt-4o-mini"
        assert settings.openai_base_url == "https://api.openai.com/v1"
        assert settings.openai_timeout_seconds == 30.0
        assert settings.openai_max_retries == 2
        assert settings.openai_max_tokens == 1024
        assert settings.openai_temperature == 0.7
        assert settings.debug is False
        assert settings.chat_memory_window_size == 10
        assert settings.chat_memory_max_tokens == 2000
        assert settings.hybrid_search_enabled is True
        assert settings.hybrid_search_default_mode == "hybrid"
        assert settings.rrf_k == 60
        assert settings.dense_weight == 0.7
        assert settings.lexical_weight == 0.3
        assert settings.jwt_algorithm == "HS256"
        assert settings.jwt_access_token_expire_minutes == 1440
        assert len(settings.jwt_secret_key) >= 16
        assert settings.embedding_send_dimensions is True
        assert settings.embedding_batch_size == 32
        assert settings.allow_legacy_unowned_access is False

    def test_env_override(self, monkeypatch) -> None:
        """Settings should pick up values from environment variables."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "60")
        monkeypatch.setenv("OPENAI_MAX_RETRIES", "5")
        monkeypatch.setenv("OPENAI_MAX_TOKENS", "2048")
        monkeypatch.setenv("OPENAI_TEMPERATURE", "0.3")
        monkeypatch.setenv("DEBUG", "true")
        monkeypatch.setenv("EMBEDDING_SEND_DIMENSIONS", "false")
        monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "64")
        monkeypatch.setenv("CHAT_MEMORY_WINDOW_SIZE", "25")
        monkeypatch.setenv("CHAT_MEMORY_MAX_TOKENS", "3500")
        monkeypatch.setenv("HYBRID_SEARCH_ENABLED", "false")
        monkeypatch.setenv("HYBRID_SEARCH_DEFAULT_MODE", "lexical")
        monkeypatch.setenv("RRF_K", "40")
        monkeypatch.setenv("DENSE_WEIGHT", "0.6")
        monkeypatch.setenv("LEXICAL_WEIGHT", "0.4")
        monkeypatch.setenv("JWT_SECRET_KEY", "custom-super-secret-jwt-key-123456")
        monkeypatch.setenv("JWT_ALGORITHM", "HS256")
        monkeypatch.setenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60")
        monkeypatch.setenv("ALLOW_LEGACY_UNOWNED_ACCESS", "true")

        settings = Settings(_env_file=None)  # type: ignore[call-arg]

        assert settings.openai_api_key == "sk-test-key"
        assert settings.openai_model == "gpt-4o"
        assert settings.openai_timeout_seconds == 60.0
        assert settings.openai_max_retries == 5
        assert settings.openai_max_tokens == 2048
        assert settings.openai_temperature == 0.3
        assert settings.debug is True
        assert settings.embedding_send_dimensions is False
        assert settings.embedding_batch_size == 64
        assert settings.chat_memory_window_size == 25
        assert settings.chat_memory_max_tokens == 3500
        assert settings.hybrid_search_enabled is False
        assert settings.hybrid_search_default_mode == "lexical"
        assert settings.rrf_k == 40
        assert settings.dense_weight == 0.6
        assert settings.lexical_weight == 0.4
        assert settings.jwt_secret_key == "custom-super-secret-jwt-key-123456"
        assert settings.jwt_algorithm == "HS256"
        assert settings.jwt_access_token_expire_minutes == 60
        assert settings.allow_legacy_unowned_access is True

    def test_extra_vars_ignored(self, monkeypatch) -> None:
        """Unknown environment variables should be silently ignored."""
        monkeypatch.setenv("TOTALLY_UNKNOWN_VAR", "whatever")
        settings = Settings(_env_file=None)  # type: ignore[call-arg]
        assert not hasattr(settings, "totally_unknown_var")

    def test_embedding_dimensions_must_match_schema(self) -> None:
        """Settings should reject embedding_dimensions values that diverge from schema."""
        valid = Settings(_env_file=None, embedding_dimensions=SCHEMA_EMBEDDING_DIMENSIONS)  # type: ignore[call-arg]
        assert valid.embedding_dimensions == SCHEMA_EMBEDDING_DIMENSIONS

        with pytest.raises(ValidationError, match="Alembic schema migration"):
            Settings(_env_file=None, embedding_dimensions=768)  # type: ignore[call-arg]

    def test_hybrid_search_default_mode_validation(self) -> None:
        """Settings should reject unsupported hybrid_search_default_mode values."""
        for valid_mode in ("hybrid", "semantic", "lexical"):
            cfg = Settings(_env_file=None, hybrid_search_default_mode=valid_mode)  # type: ignore[call-arg]
            assert cfg.hybrid_search_default_mode == valid_mode

        with pytest.raises(ValidationError):
            Settings(_env_file=None, hybrid_search_default_mode="fuzzy")  # type: ignore[call-arg]

    def test_chat_memory_max_tokens_alias_and_bounds(self) -> None:
        """Settings should accept CHAT_MEMORY_MAX_TOKENS alias and reject non-positive values."""
        cfg_alias = Settings(_env_file=None, CHAT_MEMORY_MAX_TOKENS=1500)  # type: ignore[call-arg]
        assert cfg_alias.chat_memory_max_tokens == 1500

        with pytest.raises(ValidationError):
            Settings(_env_file=None, chat_memory_max_tokens=0)  # type: ignore[call-arg]

    def test_production_rejects_weak_or_default_jwt_secret(self) -> None:
        """Production environment must reject default, insecure, or <32-char JWT secrets."""
        with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
            Settings(_env_file=None, environment="production")  # type: ignore[call-arg]

        with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                environment="production",
                jwt_secret_key="short-secret-key-20-c",
            )

        with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                environment="production",
                jwt_secret_key="prod-insecure-secret-replace-in-env-file",
            )

        strong = Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            jwt_secret_key="a-very-strong-random-production-secret-key-64-chars-long!",
        )
        assert strong.environment == "production"

    def test_env_file_loading_from_repo_or_backend(self, tmp_path, monkeypatch) -> None:
        """Settings should locate and load .env from configured locations."""
        env_content = (
            "OPENAI_MODEL=gemini-custom-model\n"
            "EMBEDDING_SEND_DIMENSIONS=true\n"
        )
        env_file = tmp_path / ".env"
        env_file.write_text(env_content, encoding="utf-8")

        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        monkeypatch.delenv("EMBEDDING_SEND_DIMENSIONS", raising=False)

        cfg = Settings(_env_file=str(env_file))  # type: ignore[call-arg]
        assert cfg.openai_model == "gemini-custom-model"
        assert cfg.embedding_send_dimensions is True
