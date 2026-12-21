"""Incremental indexing engine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from easy_rag.chunking.base import BaseChunker
from easy_rag.core.ingestion import IngestionPipeline
from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.models.document import Document
from easy_rag.models.ingestion_result import FileIngestionFailure, IngestionResult
from easy_rag.storage.manifest import DocumentManifestEntry, KnowledgeManifest
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.logging import get_logger
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore

logger = get_logger("easy_rag.core.indexing")


class IndexingEngine:
    """Coordinates incremental chunking, embedding, and vector-store upserts."""

    def __init__(
        self,
        ingestion: IngestionPipeline,
        chunker: BaseChunker,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        manifest: KnowledgeManifest,
    ) -> None:
        self.ingestion = ingestion
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.manifest = manifest
        self._collection_initialized = False
        self._collection_lock: asyncio.Lock | None = None

    def _get_collection_lock(self) -> asyncio.Lock:
        if self._collection_lock is None:
            self._collection_lock = asyncio.Lock()
        return self._collection_lock

    def index_files(
        self,
        files: list[Path],
        initial_failures: list[FileIngestionFailure] | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Incrementally index a list of files, skipping unchanged documents."""
        result = IngestionResult(failed_files=list(initial_failures or []))

        for file_path in files:
            try:
                self._index_single_file(file_path, result, metadata=metadata)
            except Exception as exc:
                logger.warning("Failed to index '%s': %s", file_path.name, exc)
                result.failed_files.append(
                    FileIngestionFailure(
                        source=str(file_path),
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )
                )
        return result

    async def aindex_files(
        self,
        files: list[Path],
        initial_failures: list[FileIngestionFailure] | None = None,
        *,
        metadata: dict[str, Any] | None = None,
        max_concurrency: int = 4,
    ) -> IngestionResult:
        """Asynchronously index files with bounded concurrency."""
        result = IngestionResult(failed_files=list(initial_failures or []))
        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _process(file_path: Path) -> None:
            async with semaphore:
                try:
                    await self._aindex_single_file(file_path, result, metadata=metadata)
                except Exception as exc:
                    logger.warning("Failed to index '%s': %s", file_path.name, exc)
                    result.failed_files.append(
                        FileIngestionFailure(
                            source=str(file_path),
                            error=str(exc),
                            error_type=type(exc).__name__,
                        )
                    )

        await asyncio.gather(*(_process(f) for f in files))
        return result

    def index_documents(
        self,
        documents: list[Document],
    ) -> IngestionResult:
        """Index pre-constructed Document objects directly."""
        result = IngestionResult()
        if not documents:
            return result

        # Group by document_id (e.g. multi-page PDF documents share document_id)
        grouped: dict[str, list[Document]] = {}
        for doc in documents:
            grouped.setdefault(doc.id, []).append(doc)

        for doc_id, docs in grouped.items():
            checksum = docs[0].checksum or ""
            existing = self.manifest.documents.get(doc_id)
            if existing and checksum and existing.checksum == checksum:
                result.documents_skipped += 1
                continue

            all_chunks = []
            next_idx = 0
            for doc in docs:
                chunks = self.chunker.chunk(doc, start_index=next_idx)
                all_chunks.extend(chunks)
                next_idx += len(chunks)

            if not all_chunks:
                continue

            texts = [c.text for c in all_chunks]
            vectors = self.embedder.embed_documents(texts)
            self._ensure_collection(len(vectors[0]))

            if existing:
                self.vector_store.delete_by_document_id(doc_id)
                result.documents_updated += 1
            else:
                result.documents_added += 1

            records = [
                VectorRecord(
                    id=chunk.id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    vector=vec,
                    metadata=chunk.metadata,
                )
                for chunk, vec in zip(all_chunks, vectors, strict=True)
            ]
            self.vector_store.upsert(records)
            result.chunks_created += len(records)

            first_meta = docs[0].metadata
            self.manifest.documents[doc_id] = DocumentManifestEntry(
                document_id=doc_id,
                source_path=str(first_meta.get("source_path", doc_id)),
                filename=str(first_meta.get("filename", doc_id)),
                checksum=checksum,
                chunk_ids=[c.id for c in all_chunks],
                metadata={k: v for k, v in first_meta.items() if k != "page"},
                indexed_at=datetime.now(timezone.utc),
            )

        return result

    def _index_single_file(
        self,
        file_path: Path,
        result: IngestionResult,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        resolved = file_path.resolve()
        doc_id = stable_document_id(resolved)
        checksum = compute_file_checksum(resolved)

        existing = self.manifest.documents.get(doc_id)
        if existing is not None and existing.checksum == checksum:
            result.documents_skipped += 1
            return

        docs = self.ingestion.load_file(resolved, metadata=metadata)
        if not docs:
            return

        all_chunks = []
        next_idx = 0
        for doc in docs:
            chunks = self.chunker.chunk(doc, start_index=next_idx)
            all_chunks.extend(chunks)
            next_idx += len(chunks)

        if not all_chunks:
            return

        vectors = self.embedder.embed_documents([c.text for c in all_chunks])
        self._ensure_collection(len(vectors[0]))

        if existing is not None:
            self.vector_store.delete_by_document_id(doc_id)
            result.documents_updated += 1
        else:
            result.documents_added += 1

        records = [
            VectorRecord(
                id=chunk.id,
                document_id=chunk.document_id,
                text=chunk.text,
                vector=vec,
                metadata=chunk.metadata,
            )
            for chunk, vec in zip(all_chunks, vectors, strict=True)
        ]
        self.vector_store.upsert(records)
        result.chunks_created += len(records)

        self.manifest.documents[doc_id] = DocumentManifestEntry(
            document_id=doc_id,
            source_path=str(resolved),
            filename=resolved.name,
            checksum=checksum,
            chunk_ids=[c.id for c in all_chunks],
            metadata=dict(metadata or {}),
            indexed_at=datetime.now(timezone.utc),
        )

    async def _aindex_single_file(
        self,
        file_path: Path,
        result: IngestionResult,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        resolved = file_path.resolve()
        doc_id = stable_document_id(resolved)
        checksum = await asyncio.to_thread(compute_file_checksum, resolved)

        existing = self.manifest.documents.get(doc_id)
        if existing is not None and existing.checksum == checksum:
            result.documents_skipped += 1
            return

        docs = await asyncio.to_thread(self.ingestion.load_file, resolved, metadata=metadata)
        if not docs:
            return

        all_chunks = []
        next_idx = 0
        for doc in docs:
            chunks = await asyncio.to_thread(self.chunker.chunk, doc, start_index=next_idx)
            all_chunks.extend(chunks)
            next_idx += len(chunks)

        if not all_chunks:
            return

        vectors = await self.embedder.aembed_documents([c.text for c in all_chunks])
        await self._aensure_collection(len(vectors[0]))

        if existing is not None:
            await self.vector_store.adelete_by_document_id(doc_id)
            result.documents_updated += 1
        else:
            result.documents_added += 1

        records = [
            VectorRecord(
                id=chunk.id,
                document_id=chunk.document_id,
                text=chunk.text,
                vector=vec,
                metadata=chunk.metadata,
            )
            for chunk, vec in zip(all_chunks, vectors, strict=True)
        ]
        await self.vector_store.aupsert(records)
        result.chunks_created += len(records)

        self.manifest.documents[doc_id] = DocumentManifestEntry(
            document_id=doc_id,
            source_path=str(resolved),
            filename=resolved.name,
            checksum=checksum,
            chunk_ids=[c.id for c in all_chunks],
            metadata=dict(metadata or {}),
            indexed_at=datetime.now(timezone.utc),
        )

    async def aindex_documents(
        self,
        documents: list[Document],
    ) -> IngestionResult:
        """Asynchronously index pre-constructed Document objects without blocking."""
        result = IngestionResult()
        if not documents:
            return result

        grouped: dict[str, list[Document]] = {}
        for doc in documents:
            grouped.setdefault(doc.id, []).append(doc)

        for doc_id, docs in grouped.items():
            checksum = docs[0].checksum or ""
            existing = self.manifest.documents.get(doc_id)
            if existing and checksum and existing.checksum == checksum:
                result.documents_skipped += 1
                continue

            all_chunks = []
            next_idx = 0
            for doc in docs:
                chunks = await asyncio.to_thread(self.chunker.chunk, doc, start_index=next_idx)
                all_chunks.extend(chunks)
                next_idx += len(chunks)

            if not all_chunks:
                continue

            vectors = await self.embedder.aembed_documents([c.text for c in all_chunks])
            await self._aensure_collection(len(vectors[0]))

            if existing:
                await self.vector_store.adelete_by_document_id(doc_id)
                result.documents_updated += 1
            else:
                result.documents_added += 1

            records = [
                VectorRecord(
                    id=chunk.id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    vector=vec,
                    metadata=chunk.metadata,
                )
                for chunk, vec in zip(all_chunks, vectors, strict=True)
            ]
            await self.vector_store.aupsert(records)
            result.chunks_created += len(records)

            first_meta = docs[0].metadata
            self.manifest.documents[doc_id] = DocumentManifestEntry(
                document_id=doc_id,
                source_path=str(first_meta.get("source_path", doc_id)),
                filename=str(first_meta.get("filename", doc_id)),
                checksum=checksum,
                chunk_ids=[c.id for c in all_chunks],
                metadata={k: v for k, v in first_meta.items() if k != "page"},
                indexed_at=datetime.now(timezone.utc),
            )

        return result

    def _ensure_collection(self, dimension: int) -> None:
        if not self._collection_initialized or self.manifest.embedding_dimension is None:
            self.vector_store.create_collection(
                CollectionConfig(
                    name=self.manifest.collection_name,
                    dimension=dimension,
                )
            )
            self.manifest.embedding_dimension = dimension
            self._collection_initialized = True

    async def _aensure_collection(self, dimension: int) -> None:
        async with self._get_collection_lock():
            if not self._collection_initialized or self.manifest.embedding_dimension is None:
                await self.vector_store.acreate_collection(
                    CollectionConfig(
                        name=self.manifest.collection_name,
                        dimension=dimension,
                    )
                )
                self.manifest.embedding_dimension = dimension
                self._collection_initialized = True
