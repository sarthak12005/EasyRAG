"""Directory synchronization engine for incremental ingestion and stale-document cleanup."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from easy_rag.core.indexing import IndexingEngine
from easy_rag.core.ingestion import IngestionPipeline
from easy_rag.exceptions import IndexingError
from easy_rag.models.ingestion_result import IngestionResult
from easy_rag.storage.manifest import KnowledgeManifest
from easy_rag.vectorstores.base import VectorStore


class SynchronizationEngine:
    """Synchronizes a local directory with the indexed knowledge base."""

    def __init__(
        self,
        ingestion: IngestionPipeline,
        indexing: IndexingEngine,
        vector_store: VectorStore,
        manifest: KnowledgeManifest,
    ) -> None:
        self.ingestion = ingestion
        self.indexing = indexing
        self.vector_store = vector_store
        self.manifest = manifest

    def sync(
        self,
        directory: str | Path,
        *,
        delete_missing: bool = True,
        recursive: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Synchronize a directory: add new, update modified, and optionally delete removed files."""
        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            raise IndexingError(
                f"Sync target directory is unavailable or not a directory: '{directory}'. "
                "Existing indexed documents were preserved."
            )

        resolved_dir = dir_path.resolve()
        files, failures = self.ingestion.discover_files(resolved_dir, recursive=recursive)
        result = self.indexing.index_files(files, failures, metadata=metadata)

        if delete_missing:
            active_paths = {f.resolve() for f in files}
            stale_doc_ids = self._find_stale_document_ids(resolved_dir, active_paths)
            for doc_id in stale_doc_ids:
                self.vector_store.delete_by_document_id(doc_id)
                self.manifest.documents.pop(doc_id, None)
                result.documents_deleted += 1

        return result

    async def async_sync(
        self,
        directory: str | Path,
        *,
        delete_missing: bool = True,
        recursive: bool = True,
        metadata: dict[str, Any] | None = None,
        max_concurrency: int = 4,
    ) -> IngestionResult:
        """Asynchronously synchronize a directory."""
        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            raise IndexingError(
                f"Sync target directory is unavailable or not a directory: '{directory}'. "
                "Existing indexed documents were preserved."
            )

        resolved_dir = dir_path.resolve()
        files, failures = await asyncio.to_thread(
            self.ingestion.discover_files,
            resolved_dir,
            recursive=recursive,
        )
        result = await self.indexing.aindex_files(
            files,
            failures,
            metadata=metadata,
            max_concurrency=max_concurrency,
        )

        if delete_missing:
            active_paths = {f.resolve() for f in files}
            stale_doc_ids = self._find_stale_document_ids(resolved_dir, active_paths)
            for doc_id in stale_doc_ids:
                await self.vector_store.adelete_by_document_id(doc_id)
                self.manifest.documents.pop(doc_id, None)
                result.documents_deleted += 1

        return result

    def _find_stale_document_ids(
        self,
        resolved_dir: Path,
        active_paths: set[Path],
    ) -> list[str]:
        stale: list[str] = []
        for doc_id, entry in self.manifest.documents.items():
            entry_path = Path(entry.source_path).resolve()
            try:
                entry_path.relative_to(resolved_dir)
            except ValueError:
                continue
            if entry_path not in active_paths:
                stale.append(doc_id)
        return stale
