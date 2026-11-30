import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ProviderName = Literal["fake", "openai", "bedrock"]


class Settings(BaseSettings):
    """Runtime configuration.

    Embedding width is part of the database schema. The default of 384 matches
    the hashing embedder and OpenAI text-embedding-3 models (which accept a
    shortened dimension). Pick a width before the first migration; changing it
    later means a new migration and a full re-index. Bedrock Titan v2 only
    supports 256, 512, and 1024.
    """

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Agentic RAG Assistant"
    environment: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    log_json: bool = True

    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"

    # NoDecode: pydantic-settings JSON-decodes list fields before validators run,
    # which rejects the comma-separated form used by Compose.
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    llm_provider: ProviderName = "fake"
    embedding_provider: ProviderName = "fake"
    embedding_dimensions: int = 384

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    bedrock_region: str = "us-east-1"
    bedrock_chat_model: str = "anthropic.claude-3-haiku-20240307-v1:0"
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"

    retrieval_top_k: int = 4
    agent_max_steps: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 120
    max_upload_bytes: int = 5_000_000

    sample_docs_dir: str = "../docs/sample"

    otel_service_name: str = "agentic-rag-backend"
    otel_exporter_otlp_endpoint: str | None = None

    # Tests set this so the fake provider does not pause between SSE tokens.
    disable_stream_pace: bool = False

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_origins(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            return json.loads(text)
        return [part.strip() for part in text.split(",") if part.strip()]

    @field_validator("embedding_dimensions")
    @classmethod
    def _positive_dimensions(cls, value: int) -> int:
        if value < 8:
            raise ValueError("embedding_dimensions must be at least 8")
        return value

    @field_validator("otel_exporter_otlp_endpoint", mode="before")
    @classmethod
    def _empty_endpoint(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
