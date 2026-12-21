"""Document manifest tracking for incremental ingestion and synchronization."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class DocumentManifestEntry(BaseModel):
    """Tracks the indexed state of a single source document."""

    document_id: str
    source_path: str
    filename: str
    checksum: str
    chunk_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    indexed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1
    previous_checksum: str | None = None
    updated_at: datetime | None = None


class KnowledgeManifest(BaseModel):
    """Tracks all indexed documents and knowledge base configuration."""

    schema_version: str = "1.0.0"
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int | None = None
    chunk_size: int = 1000
    chunk_overlap: int = 150
    chunking_strategy: str = "recursive"
    collection_name: str = "default"
    documents: dict[str, DocumentManifestEntry] = Field(default_factory=dict)
