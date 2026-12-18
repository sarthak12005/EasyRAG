"""Milvus vector store adapter (Milvus Lite, Milvus Server, and Zilliz Cloud)."""

from __future__ import annotations

import os
from typing import Any

from easy_rag.exceptions import ConfigurationError, VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore


class MilvusVectorStore(VectorStore):
    """VectorStore adapter for Milvus (local ``milvus_lite`` file, server, or Zilliz Cloud).

    Score semantics: cosine similarity returned by Milvus ``COSINE`` metric.
    """

    def __init__(
        self,
        collection_name: str = "default",
        uri: str | None = None,
        token: str | None = None,
        client: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.uri = uri or os.getenv("MILVUS_URI") or "./easyrag_milvus.db"
        self._token = token or os.getenv("MILVUS_TOKEN")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise ConfigurationError(
                "Milvus vector store requires 'pymilvus'. "
                "Install it with: pip install 'easy-knowledge-rag[milvus]'"
            ) from exc

        try:
            kwargs: dict[str, Any] = {"uri": self.uri}
            if self._token:
                kwargs["token"] = self._token
            self._client = MilvusClient(**kwargs)
            return self._client
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize Milvus client: {type(exc).__name__}") from exc

    def validate_connection(self) -> bool:
        try:
            self._get_client().list_collections()
            return True
        except Exception as exc:
            raise VectorStoreError(f"Milvus connection check failed: {exc}") from exc

    def create_collection(self, config: CollectionConfig) -> None:
        self.collection_name = config.name
        client = self._get_client()
        metric_map = {"cosine": "COSINE", "dot": "IP", "euclidean": "L2"}
        try:
            if client.has_collection(self.collection_name):
                return
            client.create_collection(
                collection_name=self.collection_name,
                dimension=config.dimension,
                metric_type=metric_map[config.distance],
                id_type="string",
                max_length=128,
                auto_id=False,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to create Milvus collection: {exc}") from exc

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        client = self._get_client()
        data = [
            {
                "id": rec.id,
                "vector": rec.vector,
                "document_id": rec.document_id,
                "text": rec.text,
                "metadata": rec.metadata,
            }
            for rec in records
        ]
        try:
            client.upsert(collection_name=self.collection_name, data=data)
        except Exception as exc:
            raise VectorStoreError(f"Milvus upsert failed: {exc}") from exc

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        client = self._get_client()
        try:
            raw = client.search(
                collection_name=self.collection_name,
                data=[vector],
                limit=top_k * 3 if filters else top_k,
                output_fields=["document_id", "text", "metadata"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Milvus search failed: {exc}") from exc

        hits = raw[0] if raw else []
        results: list[SearchResult] = []
        for hit in hits:
            score = float(hit.get("distance", 0.0))
            if score_threshold is not None and score < score_threshold:
                continue
            entity = hit.get("entity", {})
            meta = dict(entity.get("metadata") or {})
            if filters and any(meta.get(k) != v for k, v in filters.items()):
                continue
            results.append(
                SearchResult(
                    chunk_id=str(hit.get("id", "")),
                    document_id=str(entity.get("document_id", "")),
                    text=str(entity.get("text", "")),
                    score=score,
                    metadata=meta,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            self._get_client().delete(collection_name=self.collection_name, ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Milvus delete failed: {exc}") from exc

    def delete_by_document_id(self, document_id: str) -> int:
        # Escape backslashes and double quotes to prevent Milvus filter-expression injection
        safe_id = document_id.replace("\\", "\\\\").replace('"', '\\"')
        try:
            res = self._get_client().delete(
                collection_name=self.collection_name,
                filter=f'document_id == "{safe_id}"',
            )
            return int(res.get("delete_count", 0)) if isinstance(res, dict) else 1
        except Exception as exc:
            raise VectorStoreError(f"Milvus delete_by_document_id failed: {exc}") from exc

    def count(self) -> int:
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            return 0
        stats = client.get_collection_stats(self.collection_name)
        return int(stats.get("row_count", 0))
