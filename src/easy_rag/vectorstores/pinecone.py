"""Pinecone vector store adapter."""

from __future__ import annotations

import os
from typing import Any

from easy_rag.exceptions import ConfigurationError, VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore


class PineconeVectorStore(VectorStore):
    """VectorStore adapter for Pinecone indexes.

    Uses ``collection_name`` as the Pinecone namespace within the target index.
    Score semantics: cosine similarity (or index metric) returned by Pinecone.
    """

    def __init__(
        self,
        collection_name: str = "default",
        api_key: str | None = None,
        index_name: str | None = None,
        index_host: str | None = None,
        index_client: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self._api_key = api_key or os.getenv("PINECONE_API_KEY")
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        self.index_host = index_host or os.getenv("PINECONE_INDEX_HOST")
        self._index = index_client

        if self._index is None and not self._api_key:
            raise ConfigurationError(
                "Pinecone vector store requires PINECONE_API_KEY to be set."
            )
        if self._index is None and not self.index_name and not self.index_host:
            raise ConfigurationError(
                "Pinecone vector store requires PINECONE_INDEX_NAME or PINECONE_INDEX_HOST."
            )

    def _get_index(self) -> Any:
        if self._index is not None:
            return self._index
        try:
            from pinecone import Pinecone
        except ImportError as exc:
            raise ConfigurationError(
                "Pinecone vector store requires 'pinecone'. "
                "Install it with: pip install 'easy-knowledge-rag[pinecone]'"
            ) from exc

        try:
            pc = Pinecone(api_key=self._api_key)
            if self.index_host:
                self._index = pc.Index(host=self.index_host)
            else:
                self._index = pc.Index(name=self.index_name)
            return self._index
        except Exception as exc:
            raise VectorStoreError(f"Failed to connect to Pinecone index: {type(exc).__name__}") from exc

    def validate_connection(self) -> bool:
        try:
            self._get_index().describe_index_stats()
            return True
        except Exception as exc:
            raise VectorStoreError(f"Pinecone connection check failed: {type(exc).__name__}") from exc

    def create_collection(self, config: CollectionConfig) -> None:
        self.collection_name = config.name
        stats = self._get_index().describe_index_stats()
        dim = stats.get("dimension") if isinstance(stats, dict) else getattr(stats, "dimension", None)
        if dim is not None and int(dim) != config.dimension:
            raise VectorStoreError(
                f"Pinecone index dimension mismatch: existing={dim}, requested={config.dimension}."
            )

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        index = self._get_index()
        vectors = [
            {
                "id": rec.id,
                "values": rec.vector,
                "metadata": {
                    "text": rec.text,
                    "document_id": rec.document_id,
                    **rec.metadata,
                },
            }
            for rec in records
        ]
        try:
            index.upsert(vectors=vectors, namespace=self.collection_name)
        except Exception as exc:
            raise VectorStoreError(f"Pinecone upsert failed: {exc}") from exc

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        index = self._get_index()
        try:
            response = index.query(
                vector=vector,
                top_k=top_k,
                namespace=self.collection_name,
                filter=filters,
                include_metadata=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Pinecone search failed: {exc}") from exc

        matches = response.get("matches", []) if isinstance(response, dict) else response.matches
        results: list[SearchResult] = []
        for match in matches:
            score = float(match["score"] if isinstance(match, dict) else match.score)
            if score_threshold is not None and score < score_threshold:
                continue
            meta = dict(
                (match.get("metadata") if isinstance(match, dict) else match.metadata) or {}
            )
            text = str(meta.pop("text", ""))
            doc_id = str(meta.get("document_id", ""))
            rec_id = str(match["id"] if isinstance(match, dict) else match.id)
            results.append(
                SearchResult(
                    chunk_id=rec_id,
                    document_id=doc_id,
                    text=text,
                    score=score,
                    metadata=meta,
                )
            )
        return results

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            self._get_index().delete(ids=ids, namespace=self.collection_name)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Pinecone delete failed: {exc}") from exc

    def delete_by_document_id(self, document_id: str) -> int:
        try:
            self._get_index().delete(
                filter={"document_id": {"$eq": document_id}},
                namespace=self.collection_name,
            )
            return 1
        except Exception as exc:
            raise VectorStoreError(f"Pinecone delete_by_document_id failed: {exc}") from exc

    def count(self) -> int:
        stats = self._get_index().describe_index_stats()
        namespaces = (
            stats.get("namespaces", {})
            if isinstance(stats, dict)
            else getattr(stats, "namespaces", {}) or {}
        )
        ns = namespaces.get(self.collection_name)
        if ns is None:
            return 0
        return int(ns["vector_count"] if isinstance(ns, dict) else ns.vector_count)
