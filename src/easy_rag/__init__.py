"""EasyRAG: Open-source, plug-and-play Python SDK for RAG pipelines."""

from easy_rag.config import EasyRAGConfig
from easy_rag.core.bm25 import BM25Index, reciprocal_rank_fusion
from easy_rag.core.evaluation import EvalSample, EvaluationReport, RAGEvaluator
from easy_rag.core.monitoring import (
    BaseTelemetrySink,
    CallbackSink,
    InMemorySink,
    JSONLSink,
    RAGMonitor,
    TelemetryEvent,
)
from easy_rag.core.reranking import BaseReranker, CrossEncoderReranker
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

__version__ = "0.2.0"

__all__ = [
    "AsyncKnowledgeBase",
    "BM25Index",
    "BaseReranker",
    "BaseTelemetrySink",
    "CallbackSink",
    "Chunk",
    "ChunkingError",
    "ConfigurationError",
    "CrossEncoderReranker",
    "Document",
    "DocumentLoadError",
    "EasyRAGConfig",
    "EasyRAGError",
    "EmbeddingError",
    "EvalSample",
    "EvaluationReport",
    "FileIngestionFailure",
    "InMemorySink",
    "IndexingError",
    "IngestionResult",
    "JSONLSink",
    "KnowledgeBase",
    "RAGEvaluator",
    "RAGMonitor",
    "RetrievalError",
    "SearchResult",
    "StorageError",
    "TelemetryEvent",
    "UnsupportedFileFormatError",
    "VectorStoreError",
    "VectorStoreInfo",
    "__version__",
    "list_vector_stores",
    "reciprocal_rank_fusion",
    "register_vector_store",
]
