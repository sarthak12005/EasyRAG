"""Weaviate vector store adapter."""

from __future__ import annotations

import json
import os
from typing import Any

from easy_rag.exceptions import ConfigurationError, VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore


class WeaviateVectorStore(VectorStore):
    """VectorStore adapter for Weaviate (local, Docker, or Weaviate Cloud).

    Score semantics: cosine similarity derived from Weaviate distance (``1.0 - distance``).
    """

    def __init__(
        self,
        collection_name: str = "EasyRagDefault",
        url: str | None = None,
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        # Weaviate collection names are capitalized identifiers
        self.collection_name = collection_name[:1].upper() + collection_name[1:]
        self.url = url or os.getenv("WEAVIATE_URL")
        self._api_key = api_key or os.getenv("WEAVIATE_API_KEY")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import weaviate
            from weaviate.classes.init import Auth
        except ImportError as exc:
            raise ConfigurationError(
                "Weaviate vector store requires 'weaviate-client'. "
                "Install it with: pip install 'easy-knowledge-rag[weaviate]'"
            ) from exc

        try:
            if self.url and self._api_key:
                self._client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=self.url,
                    auth_credentials=Auth.api_key(self._api_key),
                )
            else:
                self._client = weaviate.connect_to_local()
            return self._client
        except Exception as exc:
            raise VectorStoreError(f"Failed to connect to Weaviate: {type(exc).__name__}") from exc

    def validate_connection(self) -> bool:
        try:
            return bool(self._get_client().is_ready())
        except Exception as exc:
            raise VectorStoreError(f"Weaviate connection check failed: {exc}") from exc

    def create_collection(self, config: CollectionConfig) -> None:
        self.collection_name = config.name[:1].upper() + config.name[1:]
        client = self._get_client()
        try:
            if client.collections.exists(self.collection_name):
                return
            from weaviate.classes.config import Configure, DataType, Property

            client.collections.create(
                name=self.collection_name,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="document_id", data_type=DataType.TEXT),
                    Property(name="metadata_json", data_type=DataType.TEXT),
                ],
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to create Weaviate collection: {exc}") from exc

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        collection = self._get_client().collections.get(self.collection_name)
        try:
            with collection.batch.dynamic() as batch:
                for rec in records:
                    batch.add_object(
                        uuid=rec.id,
                        vector=rec.vector,
                        properties={
                            "text": rec.text,
                            "document_id": rec.document_id,
                            "metadata_json": json.dumps(rec.metadata),
                        },
                    )
        except Exception as exc:
            raise VectorStoreError(f"Weaviate upsert failed: {exc}") from exc

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        collection = self._get_client().collections.get(self.collection_name)
        try:
            from weaviate.classes.query import MetadataQuery

            response = collection.query.near_vector(
                near_vector=vector,
                limit=top_k * 3 if filters else top_k,
                return_metadata=MetadataQuery(distance=True),
            )
        except Exception as exc:
            raise VectorStoreError(f"Weaviate search failed: {exc}") from exc

        results: list[SearchResult] = []
        for obj in response.objects:
            dist = getattr(obj.metadata, "distance", 0.0) or 0.0
            score = 1.0 - float(dist)
            if score_threshold is not None and score < score_threshold:
                continue
            props = dict(obj.properties or {})
            meta = json.loads(props.get("metadata_json", "{}"))
            if filters and any(meta.get(k) != v for k, v in filters.items()):
                continue
            results.append(
                SearchResult(
                    chunk_id=str(obj.uuid),
                    document_id=str(props.get("document_id", "")),
                    text=str(props.get("text", "")),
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
        collection = self._get_client().collections.get(self.collection_name)
        deleted = 0
        for rec_id in ids:
            collection.data.delete_by_id(rec_id)
            deleted += 1
        return deleted

    def delete_by_document_id(self, document_id: str) -> int:
        from weaviate.classes.query import Filter

        collection = self._get_client().collections.get(self.collection_name)
        res = collection.data.delete_many(where=Filter.by_property("document_id").equal(document_id))
        return int(getattr(res, "successful", 0))

    def count(self) -> int:
        collection = self._get_client().collections.get(self.collection_name)
        agg = collection.aggregate.over_all(total_count=True)
        return int(getattr(agg, "total_count", 0) or 0)
