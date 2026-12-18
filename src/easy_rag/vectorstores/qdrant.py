"""Qdrant vector store adapter (local mode and Qdrant Cloud)."""

from __future__ import annotations

from typing import Any

from easy_rag.exceptions import ConfigurationError, VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore


class QdrantVectorStore(VectorStore):
    """VectorStore adapter for Qdrant (local disk, in-memory, or Qdrant Cloud).

    Score semantics: cosine similarity in ``[-1.0, 1.0]`` when distance is ``cosine``.
    """

    def __init__(
        self,
        collection_name: str = "default",
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        client: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.url = url
        self._api_key = api_key
        self.path = path
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ConfigurationError(
                "Qdrant vector store requires 'qdrant-client'. "
                "Install it with: pip install 'easy-knowledge-rag[qdrant]'"
            ) from exc

        try:
            if self.url:
                self._client = QdrantClient(url=self.url, api_key=self._api_key)
            elif self.path:
                self._client = QdrantClient(path=self.path)
            else:
                self._client = QdrantClient(location=":memory:")
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize Qdrant client: {exc}") from exc
        return self._client

    def validate_connection(self) -> bool:
        try:
            client = self._get_client()
            client.get_collections()
            return True
        except Exception as exc:
            raise VectorStoreError(f"Qdrant connection check failed: {exc}") from exc

    def create_collection(self, config: CollectionConfig) -> None:
        from qdrant_client.models import Distance, VectorParams

        client = self._get_client()
        self.collection_name = config.name
        distance_map = {
            "cosine": Distance.COSINE,
            "dot": Distance.DOT,
            "euclidean": Distance.EUCLID,
        }
        try:
            if client.collection_exists(self.collection_name):
                info = client.get_collection(self.collection_name)
                existing_size = info.config.params.vectors.size
                if existing_size != config.dimension:
                    raise VectorStoreError(
                        f"Qdrant collection '{self.collection_name}' dimension mismatch: "
                        f"existing={existing_size}, requested={config.dimension}."
                    )
                return
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=config.dimension,
                    distance=distance_map[config.distance],
                ),
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to create Qdrant collection: {exc}") from exc

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        from qdrant_client.models import PointStruct

        client = self._get_client()
        points = [
            PointStruct(
                id=rec.id,
                vector=rec.vector,
                payload={
                    "text": rec.text,
                    "document_id": rec.document_id,
                    **rec.metadata,
                },
            )
            for rec in records
        ]
        try:
            client.upsert(collection_name=self.collection_name, points=points)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        client = self._get_client()
        query_filter = None
        if filters:
            conditions = []
            for key, val in filters.items():
                if isinstance(val, (list, tuple, set)):
                    conditions.append(FieldCondition(key=key, match=MatchAny(any=list(val))))
                else:
                    conditions.append(FieldCondition(key=key, match=MatchValue(value=val)))
            query_filter = Filter(must=conditions)

        try:
            response = client.query_points(
                collection_name=self.collection_name,
                query=vector,
                limit=top_k,
                query_filter=query_filter,
                score_threshold=score_threshold,
                with_payload=True,
            )
            hits = response.points
        except Exception as exc:
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        results: list[SearchResult] = []
        for hit in hits:
            payload = dict(hit.payload or {})
            text = str(payload.pop("text", ""))
            doc_id = str(payload.get("document_id", ""))
            results.append(
                SearchResult(
                    chunk_id=str(hit.id),
                    document_id=doc_id,
                    text=text,
                    score=float(hit.score),
                    metadata=payload,
                )
            )
        return results

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        from qdrant_client.models import PointIdsList

        client = self._get_client()
        try:
            client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=ids),
            )
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant delete failed: {exc}") from exc

    def delete_by_document_id(self, document_id: str) -> int:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        client = self._get_client()
        try:
            doc_filter = Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            )
            count_res = client.count(
                collection_name=self.collection_name,
                count_filter=doc_filter,
            )
            client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=doc_filter),
            )
            return int(count_res.count)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant delete_by_document_id failed: {exc}") from exc

    def count(self) -> int:
        client = self._get_client()
        try:
            if not client.collection_exists(self.collection_name):
                return 0
            return int(client.count(collection_name=self.collection_name).count)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant count failed: {exc}") from exc
