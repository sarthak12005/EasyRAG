"""Validated configuration management for EasyRAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from easy_rag.exceptions import ConfigurationError
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_chunk_params

EmbeddingProviderType = Literal["sentence-transformers", "huggingface", "openai", "gemini"]
VectorStoreType = Literal[
    "local",
    "qdrant",
    "chroma",
    "pgvector",
    "pinecone",
    "weaviate",
    "milvus",
]
ChunkingStrategyType = Literal["recursive", "fixed", "paragraph", "sentence", "semantic"]
DuplicatePolicyType = Literal["skip", "allow"]


class EasyRAGConfig(BaseSettings):
    """Central validated configuration for EasyRAG.

    Supports constructor arguments, environment variables (``RAG_*`` and standard
    provider keys such as ``OPENAI_API_KEY``, ``GEMINI_API_KEY``, ``QDRANT_URL``,
    ``QDRANT_API_KEY``), and JSON config files.

    API keys are stored using ``SecretStr`` and are excluded from serialization.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Embedding configuration
    embedding_provider: EmbeddingProviderType = Field(
        default="sentence-transformers",
        alias="RAG_EMBEDDING_PROVIDER",
    )
    embedding_model: str | None = Field(
        default=None,
        alias="RAG_EMBEDDING_MODEL",
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=2048,
        alias="RAG_EMBEDDING_BATCH_SIZE",
    )
    embedding_cache_enabled: bool = Field(
        default=True,
        alias="RAG_EMBEDDING_CACHE",
    )

    # Vector store configuration
    vector_store: VectorStoreType = Field(
        default="local",
        alias="RAG_VECTOR_DB",
    )
    collection_name: str = Field(
        default="default",
        min_length=1,
        alias="RAG_COLLECTION",
    )
    persist_directory: str | None = Field(
        default=None,
        alias="RAG_PERSIST_DIR",
    )

    # Chunking configuration
    chunk_size: int = Field(
        default=1000,
        ge=1,
        alias="RAG_CHUNK_SIZE",
    )
    chunk_overlap: int = Field(
        default=150,
        ge=0,
        alias="RAG_CHUNK_OVERLAP",
    )
    chunking_strategy: ChunkingStrategyType = Field(
        default="recursive",
        alias="RAG_CHUNKING_STRATEGY",
    )

    # Security / Limits
    max_file_size_bytes: int = Field(
        default=DEFAULT_MAX_FILE_SIZE_BYTES,
        ge=1,
        alias="RAG_MAX_FILE_SIZE_BYTES",
    )

    # Document Processing (Phase 3)
    ocr_enabled: bool = Field(
        default=False,
        alias="RAG_OCR_ENABLED",
    )
    duplicate_policy: DuplicatePolicyType = Field(
        default="skip",
        alias="RAG_DUPLICATE_POLICY",
    )

    # Provider credentials & endpoints (SecretStr prevents accidental logging)
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    qdrant_url: str | None = Field(default=None, alias="QDRANT_URL")
    qdrant_api_key: SecretStr | None = Field(default=None, alias="QDRANT_API_KEY")
    pgvector_connection_string: SecretStr | None = Field(
        default=None,
        alias="PGVECTOR_CONNECTION_STRING",
    )
    pinecone_api_key: SecretStr | None = Field(default=None, alias="PINECONE_API_KEY")
    pinecone_index_name: str | None = Field(default=None, alias="PINECONE_INDEX_NAME")
    pinecone_index_host: str | None = Field(default=None, alias="PINECONE_INDEX_HOST")
    weaviate_url: str | None = Field(default=None, alias="WEAVIATE_URL")
    weaviate_api_key: SecretStr | None = Field(default=None, alias="WEAVIATE_API_KEY")
    milvus_uri: str | None = Field(default=None, alias="MILVUS_URI")
    milvus_token: SecretStr | None = Field(default=None, alias="MILVUS_TOKEN")

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> EasyRAGConfig:
        validate_chunk_params(self.chunk_size, self.chunk_overlap)
        return self

    def resolved_embedding_model(self) -> str:
        """Return the configured embedding model or the provider's sensible default."""
        if self.embedding_model:
            return self.embedding_model
        defaults: dict[str, str] = {
            "sentence-transformers": "all-MiniLM-L6-v2",
            "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
            "openai": "text-embedding-3-small",
            "gemini": "text-embedding-004",
        }
        return defaults[self.embedding_provider]

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize non-secret configuration for persistence or diagnostics."""
        return {
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.resolved_embedding_model(),
            "embedding_batch_size": self.embedding_batch_size,
            "vector_store": self.vector_store,
            "collection_name": self.collection_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunking_strategy": self.chunking_strategy,
            "ocr_enabled": self.ocr_enabled,
            "duplicate_policy": self.duplicate_policy,
        }

    @classmethod
    def from_file(cls, path: str | Path) -> EasyRAGConfig:
        """Load configuration from a JSON file."""
        file_path = Path(path)
        if not file_path.exists():
            raise ConfigurationError(f"Configuration file not found: '{file_path}'.")
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(
                f"Failed to parse configuration file '{file_path}': {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise ConfigurationError("Configuration file must contain a JSON object.")
        return cls(**data)
