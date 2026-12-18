"""EasyRAG: Open-source, plug-and-play Python SDK for RAG pipelines."""

from easy_rag.config import EasyRAGConfig
from easy_rag.exceptions import (
    ChunkingError,
    ConfigurationError,
    DocumentLoadError,
    EasyRAGError,
    EmbeddingError,
    IndexingError,
    RetrievalError,
    StorageError,
    UnsupportedFileFormatError,
    VectorStoreError,
)
from easy_rag.knowledge_base import AsyncKnowledgeBase, KnowledgeBase
from easy_rag.models import (
    Chunk,
    Document,
    FileIngestionFailure,
    IngestionResult,
    SearchResult,
)
from easy_rag.vectorstores import VectorStoreInfo, list_vector_stores, register_vector_store

__version__ = "0.1.0"

__all__ = [
    "AsyncKnowledgeBase",
    "Chunk",
    "ChunkingError",
    "ConfigurationError",
    "Document",
    "DocumentLoadError",
    "EasyRAGConfig",
    "EasyRAGError",
    "EmbeddingError",
    "FileIngestionFailure",
    "IndexingError",
    "IngestionResult",
    "KnowledgeBase",
    "RetrievalError",
    "SearchResult",
    "StorageError",
    "UnsupportedFileFormatError",
    "VectorStoreError",
    "VectorStoreInfo",
    "__version__",
    "list_vector_stores",
    "register_vector_store",
]
