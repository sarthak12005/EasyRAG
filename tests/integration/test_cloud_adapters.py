"""Tests for cloud embedding providers and vector store adapters using mocks."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from easy_rag import KnowledgeBase, list_vector_stores, register_vector_store
from easy_rag.config import EasyRAGConfig
from easy_rag.embeddings.gemini import GeminiEmbeddingProvider
from easy_rag.embeddings.openai import OpenAIEmbeddingProvider
from easy_rag.exceptions import ConfigurationError, EmbeddingError
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord
from easy_rag.vectorstores.chroma import ChromaVectorStore
from easy_rag.vectorstores.local import LocalVectorStore
from easy_rag.vectorstores.milvus import MilvusVectorStore
from easy_rag.vectorstores.pgvector import PgVectorStore
from easy_rag.vectorstores.pinecone import PineconeVectorStore
from easy_rag.vectorstores.qdrant import QdrantVectorStore
from easy_rag.vectorstores.weaviate import WeaviateVectorStore


def test_openai_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        OpenAIEmbeddingProvider()


def test_openai_provider_with_mocked_client() -> None:
    provider = OpenAIEmbeddingProvider(api_key="sk-test-123")
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.2, 0.8]),
            SimpleNamespace(index=0, embedding=[0.9, 0.1]),
        ]
    )
    provider._client = mock_client

    vectors = provider.embed_documents(["first", "second"])
    assert vectors == [[0.9, 0.1], [0.2, 0.8]]
    assert provider.dimension == 2


def test_openai_provider_handles_api_failure_without_leaking_key() -> None:
    provider = OpenAIEmbeddingProvider(api_key="sk-super-secret", max_retries=0)
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = RuntimeError("401 Unauthorized: sk-super-secret")
    provider._client = mock_client

    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_documents(["hello"])
    assert "sk-super-secret" not in str(exc_info.value)


def test_gemini_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        GeminiEmbeddingProvider()


def test_gemini_provider_with_mocked_client() -> None:
    provider = GeminiEmbeddingProvider(api_key="gem-test-123")
    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.3, 0.7])]
    )
    provider._client = mock_client

    vec = provider.embed_query("hello gemini")
    assert vec == [0.3, 0.7]


def test_qdrant_adapter_with_mocked_client(monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide lightweight fake qdrant_client.models if qdrant-client is not installed
    fake_models = SimpleNamespace(
        Distance=SimpleNamespace(COSINE="cosine", DOT="dot", EUCLID="euclid"),
        VectorParams=lambda size, distance: {"size": size, "distance": distance},
        PointStruct=lambda id, vector, payload: {"id": id, "vector": vector, "payload": payload},
        FieldCondition=lambda key, match: {"key": key, "match": match},
        MatchValue=lambda value: {"value": value},
        MatchAny=lambda any: {"any": any},
        Filter=lambda must: {"must": must},
        PointIdsList=lambda points: {"points": points},
        FilterSelector=lambda filter: {"filter": filter},
    )
    fake_pkg = SimpleNamespace(models=fake_models)
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_pkg)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_models)

    mock_client = MagicMock()
    mock_client.collection_exists.return_value = False
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="chunk-1",
                score=0.92,
                payload={"text": "Leave policy is 20 days.", "document_id": "doc-1", "page": 2},
            )
        ]
    )

    store = QdrantVectorStore(collection_name="test_col", client=mock_client)
    store.create_collection(CollectionConfig(name="test_col", dimension=2))
    store.upsert(
        [
            VectorRecord(
                id="chunk-1",
                document_id="doc-1",
                text="Leave policy is 20 days.",
                vector=[0.1, 0.9],
                metadata={"page": 2},
            )
        ]
    )
    hits = store.search([0.1, 0.9], top_k=5, filters={"page": 2})
    assert len(hits) == 1
    assert hits[0].score == 0.92
    assert hits[0].metadata["page"] == 2


def test_chroma_adapter_with_mocked_client() -> None:
    mock_collection = MagicMock()
    mock_collection.count.return_value = 1
    mock_collection.query.return_value = {
        "ids": [["chunk-1"]],
        "documents": [["Chroma stored text."]],
        "metadatas": [[{"document_id": "doc-1", "department": "hr"}]],
        "distances": [[0.15]],
    }
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection

    store = ChromaVectorStore(collection_name="hr_docs", client=mock_client)
    store.create_collection(CollectionConfig(name="hr_docs", dimension=2))
    store.upsert(
        [
            VectorRecord(
                id="chunk-1",
                document_id="doc-1",
                text="Chroma stored text.",
                vector=[0.2, 0.8],
                metadata={"department": "hr"},
            )
        ]
    )
    hits = store.search([0.2, 0.8], top_k=3, filters={"department": "hr"})
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(0.85)
    assert hits[0].metadata["department"] == "hr"


def test_pgvector_rejects_invalid_identifier_and_missing_conn_str(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PGVECTOR_CONNECTION_STRING", raising=False)
    with pytest.raises(ConfigurationError):
        PgVectorStore(collection_name="bad-name!;DROP TABLE")
    with pytest.raises(ConfigurationError):
        PgVectorStore(collection_name="valid_name")


def test_pinecone_adapter_with_mocked_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        PineconeVectorStore()

    mock_index = MagicMock()
    mock_index.describe_index_stats.return_value = {
        "dimension": 2,
        "namespaces": {"ns1": {"vector_count": 1}},
    }
    mock_index.query.return_value = {
        "matches": [
            {
                "id": "chunk-1",
                "score": 0.91,
                "metadata": {"text": "Pinecone text.", "document_id": "doc-1", "dept": "eng"},
            }
        ]
    }
    store = PineconeVectorStore(collection_name="ns1", index_client=mock_index)
    store.create_collection(CollectionConfig(name="ns1", dimension=2))
    store.upsert(
        [
            VectorRecord(
                id="chunk-1",
                document_id="doc-1",
                text="Pinecone text.",
                vector=[0.5, 0.5],
                metadata={"dept": "eng"},
            )
        ]
    )
    hits = store.search([0.5, 0.5], top_k=3, filters={"dept": "eng"})
    assert len(hits) == 1
    assert hits[0].score == 0.91
    assert store.count() == 1


def test_weaviate_adapter_with_mocked_client(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_query_mod = SimpleNamespace(
        MetadataQuery=lambda distance: {"distance": distance},
        Filter=SimpleNamespace(
            by_property=lambda name: SimpleNamespace(equal=lambda val: {"prop": name, "val": val})
        ),
    )
    monkeypatch.setitem(sys.modules, "weaviate.classes.query", fake_query_mod)

    mock_collection = MagicMock()
    mock_collection.query.near_vector.return_value = SimpleNamespace(
        objects=[
            SimpleNamespace(
                uuid="chunk-1",
                metadata=SimpleNamespace(distance=0.2),
                properties={
                    "text": "Weaviate text.",
                    "document_id": "doc-1",
                    "metadata_json": '{"dept": "ops"}',
                },
            )
        ]
    )
    mock_client = MagicMock()
    mock_client.collections.get.return_value = mock_collection

    store = WeaviateVectorStore(collection_name="Docs", client=mock_client)
    hits = store.search([0.4, 0.6], top_k=3, filters={"dept": "ops"})
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(0.8)
    assert hits[0].metadata["dept"] == "ops"


def test_milvus_adapter_with_mocked_client() -> None:
    mock_client = MagicMock()
    mock_client.has_collection.return_value = True
    mock_client.get_collection_stats.return_value = {"row_count": 1}
    mock_client.search.return_value = [
        [
            {
                "id": "chunk-1",
                "distance": 0.95,
                "entity": {
                    "document_id": "doc-1",
                    "text": "Milvus text.",
                    "metadata": {"dept": "sec"},
                },
            }
        ]
    ]
    store = MilvusVectorStore(collection_name="milvus_docs", client=mock_client)
    hits = store.search([0.3, 0.7], top_k=3, filters={"dept": "sec"})
    assert len(hits) == 1
    assert hits[0].score == 0.95
    assert store.count() == 1


def test_list_and_register_vector_stores() -> None:
    stores = KnowledgeBase.available_vector_stores()
    names = {s.name for s in stores}
    assert {"local", "qdrant", "chroma", "pgvector", "pinecone", "weaviate", "milvus"}.issubset(
        names
    )
    local_info = next(s for s in stores if s.name == "local")
    assert local_info.installed is True

    register_vector_store("custom_mem", lambda cfg: LocalVectorStore(cfg.collection_name))
    all_names = {s.name for s in list_vector_stores()}
    assert "custom_mem" in all_names
    cfg = EasyRAGConfig.model_validate({"collection_name": "c1"})
    assert cfg.collection_name == "c1"
