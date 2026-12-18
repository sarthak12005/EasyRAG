"""Ingestion and synchronization result data models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FileIngestionFailure(BaseModel):
    """Details about a single file that failed during ingestion."""

    source: str
    error: str
    error_type: str = "DocumentLoadError"


class IngestionResult(BaseModel):
    """Summary of an ingestion or synchronization operation.

    Attributes:
        documents_added: Number of newly indexed documents.
        documents_updated: Number of modified documents re-indexed.
        documents_skipped: Number of unchanged documents skipped.
        documents_deleted: Number of stale documents removed (during sync).
        chunks_created: Total number of chunks indexed.
        failed_files: List of files that failed to ingest with error details.
    """

    documents_added: int = 0
    documents_updated: int = 0
    documents_skipped: int = 0
    documents_deleted: int = 0
    chunks_created: int = 0
    failed_files: list[FileIngestionFailure] = Field(default_factory=list)

    @property
    def total_processed(self) -> int:
        """Total number of documents added or updated."""
        return self.documents_added + self.documents_updated

    @property
    def has_failures(self) -> bool:
        """Whether any files failed during the operation."""
        return len(self.failed_files) > 0
