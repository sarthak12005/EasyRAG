"""ChromaDB vector store adapter."""

from __future__ import annotations

from typing import Any

from easy_rag.exceptions import ConfigurationError, VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore


def _sanitize_chroma_metadata(meta: dict[str, Any], document_id: str) -> dict[str, Any]:
    """Chroma only accepts str, int, float, or bool metadata values."""
    clean: dict[str, Any] = {"document_id": document_id}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is not None:
            clean[k] = str(v)
    return clean


class ChromaVectorStore(VectorStore):
    """VectorStore adapter for ChromaDB (ephemeral or persistent local directory).

    Score semantics: converted from cosine distance via ``1.0 - distance`` so higher is better.
    """

    def __init__(
        self,
        collection_name: str = "default",
        persist_directory: str | None = None,
        client: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self._client = client
        self._collection: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import chromadb
        except ImportError as exc:
            raise ConfigurationError(
                "Chroma vector store requires 'chromadb'. "
                "Install it with: pip install 'easy-knowledge-rag[chroma]'"
            ) from exc

        try:
            if self.persist_directory:
                self._client = chromadb.PersistentClient(path=self.persist_directory)
            else:
                self._client = chromadb.Client()
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize Chroma client: {exc}") from exc
        return self._client

    def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        client = self._get_client()
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._collection

    def validate_connection(self) -> bool:
        try:
            self._get_client().heartbeat()
            return True
        except Exception as exc:
            raise VectorStoreError(f"Chroma connection check failed: {exc}") from exc

    def create_collection(self, config: CollectionConfig) -> None:
        self.collection_name = config.name
        try:
            self._collection = self._get_client().get_or_create_collection(
                name=config.name,
                metadata={"hnsw:space": config.distance if config.distance != "euclidean" else "l2"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to create Chroma collection: {exc}") from exc

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        collection = self._get_collection()
        try:
            collection.upsert(
                ids=[r.id for r in records],
                embeddings=[r.vector for r in records],
                documents=[r.text for r in records],
                metadatas=[_sanitize_chroma_metadata(r.metadata, r.document_id) for r in records],
            )
        except Exception as exc:
            raise VectorStoreError(f"Chroma upsert failed: {exc}") from exc

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        collection = self._get_collection()
        if collection.count() == 0:
            return []

        where: dict[str, Any] | None = None
        if filters:
            if len(filters) == 1:
                where = dict(filters)
            else:
                where = {"$and": [{k: v} for k, v in filters.items()]}

        try:
            raw = collection.query(
                query_embeddings=[vector],
                n_results=min(top_k, collection.count()),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Chroma search failed: {exc}") from exc

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        results: list[SearchResult] = []
        for rec_id, text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            score = 1.0 - float(dist)
            if score_threshold is not None and score < score_threshold:
                continue
            meta_dict = dict(meta or {})
            results.append(
                SearchResult(
                    chunk_id=str(rec_id),
                    document_id=str(meta_dict.get("document_id", "")),
                    text=str(text),
                    score=score,
                    metadata=meta_dict,
                )
            )
        return results

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        collection = self._get_collection()
        try:
            collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Chroma delete failed: {exc}") from exc

    def delete_by_document_id(self, document_id: str) -> int:
        collection = self._get_collection()
        try:
            existing = collection.get(where={"document_id": document_id}, include=[])
            ids = existing.get("ids", [])
            if ids:
                collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Chroma delete_by_document_id failed: {exc}") from exc

    def count(self) -> int:
        try:
            return int(self._get_collection().count())
        except Exception as exc:
            raise VectorStoreError(f"Chroma count failed: {exc}") from exc
