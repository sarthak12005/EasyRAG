"""Custom exception hierarchy for EasyRAG."""

from __future__ import annotations


class EasyRAGError(Exception):
    """Base exception for all EasyRAG errors."""


class ConfigurationError(EasyRAGError):
    """Raised when configuration is invalid or missing required credentials."""


class DocumentLoadError(EasyRAGError):
    """Raised when a document cannot be read or parsed."""


class UnsupportedFileFormatError(DocumentLoadError):
    """Raised when a file format is not supported by any registered loader."""


class ChunkingError(EasyRAGError):
    """Raised when text chunking fails or receives invalid parameters."""


class EmbeddingError(EasyRAGError):
    """Raised when generating embeddings fails."""


class VectorStoreError(EasyRAGError):
    """Raised when a vector store operation fails."""


class RetrievalError(EasyRAGError):
    """Raised when semantic retrieval fails."""


class StorageError(EasyRAGError):
    """Raised when saving, loading, or migrating local storage fails."""


class IndexingError(EasyRAGError):
    """Raised when indexing or synchronization fails."""
