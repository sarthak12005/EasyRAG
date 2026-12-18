"""Public data models for EasyRAG."""

from easy_rag.models.chunk import Chunk
from easy_rag.models.document import Document
from easy_rag.models.ingestion_result import FileIngestionFailure, IngestionResult
from easy_rag.models.search_result import SearchResult

__all__ = [
    "Chunk",
    "Document",
    "FileIngestionFailure",
    "IngestionResult",
    "SearchResult",
]
