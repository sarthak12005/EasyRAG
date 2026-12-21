"""Public KnowledgeBase and AsyncKnowledgeBase interfaces."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from easy_rag.chunking import BaseChunker, create_chunker
from easy_rag.config import (
    ChunkingStrategyType,
    DuplicatePolicyType,
    EasyRAGConfig,
    EmbeddingProviderType,
    VectorStoreType,
)
from easy_rag.core.bm25 import BM25Index
from easy_rag.core.indexing import IndexingEngine
from easy_rag.core.ingestion import IngestionPipeline
from easy_rag.core.monitoring import BaseTelemetrySink, RAGMonitor
from easy_rag.core.reranking import BaseReranker
from easy_rag.core.retrieval import RetrievalEngine, SearchMode
from easy_rag.core.synchronization import SynchronizationEngine
from easy_rag.embeddings import EmbeddingProvider, create_embedding_provider
from easy_rag.exceptions import ConfigurationError, StorageError, VectorStoreError
from easy_rag.loaders import LoaderRegistry, create_default_registry
from easy_rag.models.document import Document
from easy_rag.models.ingestion_result import IngestionResult
from easy_rag.models.search_result import SearchResult
from easy_rag.storage.local_storage import LocalKnowledgeStorage
from easy_rag.storage.manifest import KnowledgeManifest
from easy_rag.utils.hashing import compute_text_checksum, stable_document_id
from easy_rag.vectorstores import (
    CollectionConfig,
    VectorRecord,
    VectorStore,
    VectorStoreInfo,
    create_vector_store,
    list_vector_stores,
)
from easy_rag.vectorstores.local import LocalVectorStore


class _BaseKnowledgeBase:
    """Shared initialization and wiring for synchronous and asynchronous KnowledgeBase."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProviderType = "sentence-transformers",
        embedding_model: str | None = None,
        vector_store: VectorStoreType = "local",
        collection_name: str = "default",
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        chunking_strategy: ChunkingStrategyType = "recursive",
        persist_directory: str | None = None,
        ocr_enabled: bool = False,
        duplicate_policy: DuplicatePolicyType = "skip",
        monitoring: bool = False,
        telemetry_sink: BaseTelemetrySink | None = None,
        reranker: BaseReranker | None = None,
        config: EasyRAGConfig | None = None,
        embedder: EmbeddingProvider | None = None,
        vector_store_instance: VectorStore | None = None,
        chunker: BaseChunker | None = None,
        loader_registry: LoaderRegistry | None = None,
        manifest: KnowledgeManifest | None = None,
    ) -> None:
        if config is None:
            config = EasyRAGConfig.model_validate(
                {
                    "embedding_provider": embedding_provider,
                    "embedding_model": embedding_model,
                    "vector_store": vector_store,
                    "collection_name": collection_name,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "chunking_strategy": chunking_strategy,
                    "persist_directory": persist_directory,
                    "ocr_enabled": ocr_enabled,
                    "duplicate_policy": duplicate_policy,
                }
            )
        self.config = config
        self.registry = loader_registry or create_default_registry(ocr_enabled=config.ocr_enabled)
        self.embedder = embedder or create_embedding_provider(config)
        self.vector_store = vector_store_instance or create_vector_store(config)

        if chunker is not None:
            self.chunker = chunker
        elif config.chunking_strategy == "semantic":
            self.chunker = create_chunker(
                "semantic",
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                embed_fn=self.embedder.embed_documents,
            )
        else:
            self.chunker = create_chunker(
                config.chunking_strategy,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )

        self.manifest = manifest or KnowledgeManifest(
            embedding_provider=config.embedding_provider,
            embedding_model=config.resolved_embedding_model(),
            embedding_dimension=self.embedder.dimension,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            chunking_strategy=config.chunking_strategy,
            collection_name=config.collection_name,
        )

        self.bm25_index = BM25Index()
        self.reranker = reranker
        self.monitor: RAGMonitor | None = (
            RAGMonitor(sink=telemetry_sink) if (monitoring or telemetry_sink is not None) else None
        )
        if isinstance(self.vector_store, LocalVectorStore):
            for rec in self.vector_store.all_records():
                self.bm25_index.add(rec.id, rec.document_id, rec.text, rec.metadata)

        self._ingestion = IngestionPipeline(
            registry=self.registry,
            max_file_size_bytes=config.max_file_size_bytes,
        )
        self._indexing = IndexingEngine(
            ingestion=self._ingestion,
            chunker=self.chunker,
            embedder=self.embedder,
            vector_store=self.vector_store,
            manifest=self.manifest,
            duplicate_policy=config.duplicate_policy,
            bm25_index=self.bm25_index,
            monitor=self.monitor,
        )
        self._retrieval = RetrievalEngine(
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            reranker=self.reranker,
            monitor=self.monitor,
        )
        self._sync = SynchronizationEngine(
            ingestion=self._ingestion,
            indexing=self._indexing,
            vector_store=self.vector_store,
            manifest=self.manifest,
        )

    def _resolve_document_id(self, identifier: str) -> str | None:
        """Resolve an exact document_id or unique filename/stem match in the manifest."""
        if identifier in self.manifest.documents:
            return identifier

        matches: list[str] = [
            doc_id
            for doc_id, entry in self.manifest.documents.items()
            if entry.filename == identifier or Path(entry.filename).stem == identifier
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ConfigurationError(
                f"Ambiguous document identifier '{identifier}' matches {len(matches)} documents. "
                "Please pass the exact document_id."
            )
        return None

    @staticmethod
    def available_vector_stores() -> list[VectorStoreInfo]:
        """List all supported vector databases, their modes, and install status."""
        return list_vector_stores()

    def health_check(self) -> dict[str, Any]:
        """Check vector store connectivity and report safe diagnostic metadata."""
        vector_ok = False
        vector_error: str | None = None
        try:
            vector_ok = bool(self.vector_store.validate_connection())
        except Exception as exc:
            vector_error = type(exc).__name__

        chunk_count: int | None = None
        if vector_ok:
            try:
                chunk_count = self.vector_store.count()
            except Exception:
                chunk_count = None

        status = "healthy" if vector_ok else "degraded"
        return {
            "status": status,
            "vector_store": {
                "type": self.config.vector_store,
                "collection_name": self.manifest.collection_name,
                "connected": vector_ok,
                "chunk_count": chunk_count,
                "error": vector_error,
            },
            "embedding": {
                "provider": self.manifest.embedding_provider,
                "model": self.manifest.embedding_model,
                "dimension": self.embedder.dimension or self.manifest.embedding_dimension,
            },
            "document_count": len(self.manifest.documents),
        }

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the knowledge base."""
        return {
            "collection_name": self.manifest.collection_name,
            "embedding_provider": self.manifest.embedding_provider,
            "embedding_model": self.manifest.embedding_model,
            "embedding_dimension": self.manifest.embedding_dimension,
            "vector_store": self.config.vector_store,
            "document_count": len(self.manifest.documents),
            "chunk_count": self.vector_store.count(),
        }


class KnowledgeBase(_BaseKnowledgeBase):
    """Synchronous plug-and-play interface for EasyRAG."""

    @classmethod
    def from_env(cls, **overrides: Any) -> KnowledgeBase:
        """Create a KnowledgeBase configured from environment variables (and optional .env)."""
        config = EasyRAGConfig(**overrides)
        return cls(config=config)

    @classmethod
    def from_config(cls, config: EasyRAGConfig, **kwargs: Any) -> KnowledgeBase:
        """Create a KnowledgeBase from an explicit EasyRAGConfig object."""
        return cls(config=config, **kwargs)

    def add(
        self,
        sources: str | Path | Sequence[str | Path],
        *,
        metadata: dict[str, Any] | None = None,
        recursive: bool = True,
    ) -> IngestionResult:
        """Ingest one or more files or directories incrementally."""
        files, failures = self._ingestion.discover_files(sources, recursive=recursive)
        return self._indexing.index_files(files, failures, metadata=metadata)

    def add_texts(
        self,
        texts: Sequence[str],
        *,
        metadatas: Sequence[dict[str, Any]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> IngestionResult:
        """Ingest raw text strings directly without files."""
        if metadatas is not None and len(metadatas) != len(texts):
            raise ConfigurationError("Length of 'metadatas' must match 'texts'.")
        if document_ids is not None and len(document_ids) != len(texts):
            raise ConfigurationError("Length of 'document_ids' must match 'texts'.")

        docs: list[Document] = []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                continue
            checksum = compute_text_checksum(text)
            doc_id = (
                document_ids[idx]
                if document_ids is not None
                else stable_document_id(f"inline:{checksum}")
            )
            meta = dict(metadatas[idx]) if metadatas is not None else {}
            meta.setdefault("document_id", doc_id)
            meta.setdefault("source_path", f"inline:{doc_id}")
            meta.setdefault("filename", f"{doc_id}.txt")
            docs.append(Document(id=doc_id, text=text, metadata=meta, checksum=checksum))

        return self._indexing.index_documents(docs)

    def sync(
        self,
        directory: str | Path,
        *,
        delete_missing: bool = True,
        recursive: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Synchronize a directory with the knowledge base."""
        return self._sync.sync(
            directory,
            delete_missing=delete_missing,
            recursive=recursive,
            metadata=metadata,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        *,
        mode: SearchMode = "dense",
        rerank: bool = False,
    ) -> list[SearchResult]:
        """Search the knowledge base using dense, BM25 keyword, or hybrid RRF retrieval."""
        return self._retrieval.search(
            query=query,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold,
            mode=mode,
            rerank=rerank,
        )

    def delete(self, document_id: str) -> int:
        """Delete a document and all of its chunks by document_id, filename, or stem."""
        resolved_id = self._resolve_document_id(document_id)
        if resolved_id is None:
            return 0
        deleted = self.vector_store.delete_by_document_id(resolved_id)
        self.bm25_index.remove_by_document_id(resolved_id)
        self.manifest.documents.pop(resolved_id, None)
        return deleted

    def export_records(self) -> list[VectorRecord]:
        """Export all stored vector records from a local vector store."""
        if not isinstance(self.vector_store, LocalVectorStore):
            raise VectorStoreError(
                "export_records() is currently only supported for the 'local' vector store."
            )
        return self.vector_store.all_records()

    def import_records(self, records: Sequence[VectorRecord], *, batch_size: int = 100) -> int:
        """Import pre-embedded VectorRecord objects into the current vector store."""
        if not records:
            return 0
        dim = len(records[0].vector)
        if dim == 0:
            raise VectorStoreError("Cannot import records with empty embedding vectors.")
        self.vector_store.create_collection(
            CollectionConfig(name=self.manifest.collection_name, dimension=dim)
        )
        self.manifest.embedding_dimension = dim
        step = max(1, batch_size)
        for start in range(0, len(records), step):
            self.vector_store.upsert(list(records[start : start + step]))
        return len(records)

    def migrate_to(
        self,
        target_vector_store: VectorStore,
        *,
        collection_name: str | None = None,
        reembed: bool = False,
        batch_size: int = 100,
    ) -> int:
        """Migrate indexed records from this KnowledgeBase into a target VectorStore."""
        records = self.export_records()
        if not records:
            return 0

        if reembed:
            vectors = self.embedder.embed_documents([r.text for r in records])
            records = [
                r.model_copy(update={"vector": vec})
                for r, vec in zip(records, vectors, strict=True)
            ]

        dim = len(records[0].vector)
        if any(len(r.vector) != dim for r in records):
            raise VectorStoreError("Cannot migrate records with inconsistent vector dimensions.")

        target_collection = collection_name or self.manifest.collection_name
        target_vector_store.create_collection(
            CollectionConfig(name=target_collection, dimension=dim)
        )

        step = max(1, batch_size)
        for start in range(0, len(records), step):
            target_vector_store.upsert(records[start : start + step])
        return len(records)

    def save(self, path: str | Path, *, create_backup: bool = True) -> Path:
        """Save a local knowledge base to a portable ``.knowledge`` SQLite file."""
        if not isinstance(self.vector_store, LocalVectorStore):
            raise StorageError(
                "save() is only supported for the 'local' vector store. "
                "Remote vector databases persist data directly on their server."
            )
        return Path(
            LocalKnowledgeStorage.save(
                path,
                self.manifest,
                self.vector_store.all_records(),
                create_backup=create_backup,
            )
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> KnowledgeBase:
        """Load a portable ``.knowledge`` file into a ready-to-search KnowledgeBase."""
        manifest, records = LocalKnowledgeStorage.load(path)
        config = EasyRAGConfig.model_validate(
            {
                "embedding_provider": manifest.embedding_provider,
                "embedding_model": manifest.embedding_model,
                "vector_store": "local",
                "collection_name": manifest.collection_name,
                "chunk_size": manifest.chunk_size,
                "chunk_overlap": manifest.chunk_overlap,
                "chunking_strategy": manifest.chunking_strategy,
            }
        )
        store = LocalVectorStore(collection_name=manifest.collection_name)
        if manifest.embedding_dimension is not None:
            store.create_collection(
                CollectionConfig(
                    name=manifest.collection_name,
                    dimension=manifest.embedding_dimension,
                )
            )
        if records:
            store.upsert(records)

        kb = cls(
            config=config,
            embedder=embedder,
            vector_store_instance=store,
            manifest=manifest,
        )
        if (
            kb.embedder.dimension is not None
            and manifest.embedding_dimension is not None
            and kb.embedder.dimension != manifest.embedding_dimension
        ):
            raise StorageError(
                f"Incompatible embedding dimension: saved={manifest.embedding_dimension}, "
                f"current={kb.embedder.dimension}."
            )
        return kb


class AsyncKnowledgeBase(_BaseKnowledgeBase):
    """Asynchronous plug-and-play interface for FastAPI and async Python apps."""

    @classmethod
    def from_env(cls, **overrides: Any) -> AsyncKnowledgeBase:
        """Create an AsyncKnowledgeBase configured from environment variables."""
        config = EasyRAGConfig(**overrides)
        return cls(config=config)

    @classmethod
    def from_config(cls, config: EasyRAGConfig, **kwargs: Any) -> AsyncKnowledgeBase:
        """Create an AsyncKnowledgeBase from an explicit EasyRAGConfig object."""
        return cls(config=config, **kwargs)

    async def add(
        self,
        sources: str | Path | Sequence[str | Path],
        *,
        metadata: dict[str, Any] | None = None,
        recursive: bool = True,
        max_concurrency: int = 4,
    ) -> IngestionResult:
        """Asynchronously ingest one or more files or directories without blocking."""
        files, failures = await asyncio.to_thread(
            self._ingestion.discover_files,
            sources,
            recursive=recursive,
        )
        return await self._indexing.aindex_files(
            files,
            failures,
            metadata=metadata,
            max_concurrency=max_concurrency,
        )

    async def add_texts(
        self,
        texts: Sequence[str],
        *,
        metadatas: Sequence[dict[str, Any]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> IngestionResult:
        """Asynchronously ingest raw text strings directly without files."""
        if metadatas is not None and len(metadatas) != len(texts):
            raise ConfigurationError("Length of 'metadatas' must match 'texts'.")
        if document_ids is not None and len(document_ids) != len(texts):
            raise ConfigurationError("Length of 'document_ids' must match 'texts'.")

        docs: list[Document] = []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                continue
            checksum = compute_text_checksum(text)
            doc_id = (
                document_ids[idx]
                if document_ids is not None
                else stable_document_id(f"inline:{checksum}")
            )
            meta = dict(metadatas[idx]) if metadatas is not None else {}
            meta.setdefault("document_id", doc_id)
            meta.setdefault("source_path", f"inline:{doc_id}")
            meta.setdefault("filename", f"{doc_id}.txt")
            docs.append(Document(id=doc_id, text=text, metadata=meta, checksum=checksum))

        return await self._indexing.aindex_documents(docs)

    async def sync(
        self,
        directory: str | Path,
        *,
        delete_missing: bool = True,
        recursive: bool = True,
        metadata: dict[str, Any] | None = None,
        max_concurrency: int = 4,
    ) -> IngestionResult:
        """Asynchronously synchronize a directory with the knowledge base."""
        return await self._sync.async_sync(
            directory,
            delete_missing=delete_missing,
            recursive=recursive,
            metadata=metadata,
            max_concurrency=max_concurrency,
        )

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        *,
        mode: SearchMode = "dense",
        rerank: bool = False,
    ) -> list[SearchResult]:
        """Asynchronously search using dense, BM25 keyword, or hybrid RRF retrieval."""
        return await self._retrieval.asearch(
            query=query,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold,
            mode=mode,
            rerank=rerank,
        )

    async def delete(self, document_id: str) -> int:
        """Asynchronously delete a document and all of its chunks."""
        resolved_id = self._resolve_document_id(document_id)
        if resolved_id is None:
            return 0
        deleted = await self.vector_store.adelete_by_document_id(resolved_id)
        self.bm25_index.remove_by_document_id(resolved_id)
        self.manifest.documents.pop(resolved_id, None)
        return deleted

    async def astats(self) -> dict[str, Any]:
        """Asynchronously return summary statistics about the knowledge base."""
        chunk_count = await self.vector_store.acount()
        return {
            "collection_name": self.manifest.collection_name,
            "embedding_provider": self.manifest.embedding_provider,
            "embedding_model": self.manifest.embedding_model,
            "embedding_dimension": self.manifest.embedding_dimension,
            "vector_store": self.config.vector_store,
            "document_count": len(self.manifest.documents),
            "chunk_count": chunk_count,
        }

    async def ahealth_check(self) -> dict[str, Any]:
        """Asynchronously check vector store connectivity and safe diagnostic metadata."""
        vector_ok = False
        vector_error: str | None = None
        try:
            vector_ok = bool(await self.vector_store.avalidate_connection())
        except Exception as exc:
            vector_error = type(exc).__name__

        chunk_count: int | None = None
        if vector_ok:
            try:
                chunk_count = await self.vector_store.acount()
            except Exception:
                chunk_count = None

        status = "healthy" if vector_ok else "degraded"
        return {
            "status": status,
            "vector_store": {
                "type": self.config.vector_store,
                "collection_name": self.manifest.collection_name,
                "connected": vector_ok,
                "chunk_count": chunk_count,
                "error": vector_error,
            },
            "embedding": {
                "provider": self.manifest.embedding_provider,
                "model": self.manifest.embedding_model,
                "dimension": self.embedder.dimension or self.manifest.embedding_dimension,
            },
            "document_count": len(self.manifest.documents),
        }

    async def export_records(self) -> list[VectorRecord]:
        """Asynchronously export all stored vector records from a local vector store."""
        if not isinstance(self.vector_store, LocalVectorStore):
            raise VectorStoreError(
                "export_records() is currently only supported for the 'local' vector store."
            )
        return await asyncio.to_thread(self.vector_store.all_records)

    async def import_records(
        self,
        records: Sequence[VectorRecord],
        *,
        batch_size: int = 100,
    ) -> int:
        """Asynchronously import pre-embedded VectorRecord objects."""
        if not records:
            return 0
        dim = len(records[0].vector)
        if dim == 0:
            raise VectorStoreError("Cannot import records with empty embedding vectors.")
        await self.vector_store.acreate_collection(
            CollectionConfig(name=self.manifest.collection_name, dimension=dim)
        )
        self.manifest.embedding_dimension = dim
        step = max(1, batch_size)
        for start in range(0, len(records), step):
            await self.vector_store.aupsert(list(records[start : start + step]))
        return len(records)

    async def migrate_to(
        self,
        target_vector_store: VectorStore,
        *,
        collection_name: str | None = None,
        reembed: bool = False,
        batch_size: int = 100,
    ) -> int:
        """Asynchronously migrate indexed records into a target VectorStore."""
        records = await self.export_records()
        if not records:
            return 0

        if reembed:
            vectors = await self.embedder.aembed_documents([r.text for r in records])
            records = [
                r.model_copy(update={"vector": vec})
                for r, vec in zip(records, vectors, strict=True)
            ]

        dim = len(records[0].vector)
        if any(len(r.vector) != dim for r in records):
            raise VectorStoreError("Cannot migrate records with inconsistent vector dimensions.")

        target_collection = collection_name or self.manifest.collection_name
        await target_vector_store.acreate_collection(
            CollectionConfig(name=target_collection, dimension=dim)
        )

        step = max(1, batch_size)
        for start in range(0, len(records), step):
            await target_vector_store.aupsert(records[start : start + step])
        return len(records)

    async def save(self, path: str | Path, *, create_backup: bool = True) -> Path:
        """Asynchronously save a local knowledge base to a portable ``.knowledge`` file."""
        if not isinstance(self.vector_store, LocalVectorStore):
            raise StorageError(
                "save() is only supported for the 'local' vector store. "
                "Remote vector databases persist data directly on their server."
            )
        return Path(
            await asyncio.to_thread(
                LocalKnowledgeStorage.save,
                path,
                self.manifest,
                self.vector_store.all_records(),
                create_backup=create_backup,
            )
        )

    @classmethod
    async def load(
        cls,
        path: str | Path,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> AsyncKnowledgeBase:
        """Asynchronously load a portable ``.knowledge`` file into an AsyncKnowledgeBase."""
        manifest, records = await asyncio.to_thread(LocalKnowledgeStorage.load, path)
        config = EasyRAGConfig.model_validate(
            {
                "embedding_provider": manifest.embedding_provider,
                "embedding_model": manifest.embedding_model,
                "vector_store": "local",
                "collection_name": manifest.collection_name,
                "chunk_size": manifest.chunk_size,
                "chunk_overlap": manifest.chunk_overlap,
                "chunking_strategy": manifest.chunking_strategy,
            }
        )
        store = LocalVectorStore(collection_name=manifest.collection_name)
        if manifest.embedding_dimension is not None:
            await store.acreate_collection(
                CollectionConfig(
                    name=manifest.collection_name,
                    dimension=manifest.embedding_dimension,
                )
            )
        if records:
            await store.aupsert(records)

        kb = cls(
            config=config,
            embedder=embedder,
            vector_store_instance=store,
            manifest=manifest,
        )
        if (
            kb.embedder.dimension is not None
            and manifest.embedding_dimension is not None
            and kb.embedder.dimension != manifest.embedding_dimension
        ):
            raise StorageError(
                f"Incompatible embedding dimension: saved={manifest.embedding_dimension}, "
                f"current={kb.embedder.dimension}."
            )
        return kb
