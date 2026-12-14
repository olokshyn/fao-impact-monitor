"""Connection and embedding settings for the ESS pgvector store."""

from __future__ import annotations

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class PgVectorConfig(BaseSettings):
    """Literature pgvector settings.

    Connection fields accept either ``DB_*`` or ``POSTGRES_*``. This is a
    different vector space from ``VectorStoreConfig`` (Titan, 1024 dimensions).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_host: str = Field(validation_alias=AliasChoices("DB_HOST", "POSTGRES_HOST"))
    db_port: int = Field(
        default=5432,
        validation_alias=AliasChoices("DB_PORT", "POSTGRES_PORT"),
    )
    db_name: str = Field(validation_alias=AliasChoices("DB_NAME", "POSTGRES_DB"))
    db_username: str = Field(
        validation_alias=AliasChoices("DB_USERNAME", "POSTGRES_USERNAME")
    )
    db_password: SecretStr = Field(
        validation_alias=AliasChoices("DB_PASSWORD", "POSTGRES_PASSWORD")
    )
    db_sslmode: str = Field(
        default="disable",
        validation_alias=AliasChoices("DB_SSLMODE", "POSTGRES_SSLMODE"),
    )
    embedding_model: str = Field(
        default="gemini/gemini-embedding-2",
        validation_alias="EMBEDDING_MODEL",
    )
    embedding_dimensions: int = Field(
        default=3072,
        validation_alias="EMBEDDING_DIMENSIONS",
    )
    embedding_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="EMBEDDING_API_KEY",
    )

    @model_validator(mode="after")
    def require_tls_for_remote_host(self) -> PgVectorConfig:
        """Remote hosts use TLS unless a mode other than disable is set."""
        if (
            self.db_sslmode.strip().lower() == "disable"
            and self.db_host.strip().lower() not in _LOCAL_HOSTS
        ):
            self.db_sslmode = "require"
        return self


def load_pgvector_config() -> PgVectorConfig:
    """Read pgvector settings from the environment and ``.env``."""
    # Required fields are filled from the environment. mypy does not model that.
    return PgVectorConfig()  # type: ignore[call-arg]
