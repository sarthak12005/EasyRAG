"""Vector store interfaces, discovery, and factory."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable

from pydantic import BaseModel

from easy_rag.config import EasyRAGConfig
from easy_rag.exceptions import ConfigurationError
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore
from easy_rag.vectorstores.local import LocalVectorStore

VectorStoreFactory = Callable[[EasyRAGConfig], VectorStore]
_CUSTOM_VECTOR_STORES: dict[str, VectorStoreFactory] = {}


class VectorStoreInfo(BaseModel):
    """Describes a supported vector database backend and its setup requirements."""

    name: str
    mode: str
    description: str
    install_extra: str | None
    env_vars: list[str]
    installed: bool


def _is_module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def register_vector_store(name: str, factory: VectorStoreFactory) -> None:
    """Register a custom VectorStore factory by name."""
    normalized = name.strip().lower()
    if not normalized:
        raise ConfigurationError("Vector store name cannot be empty.")
    _CUSTOM_VECTOR_STORES[normalized] = factory


def list_vector_stores() -> list[VectorStoreInfo]:
    """Return metadata and installation status for all supported vector databases."""
    builtins = [
        VectorStoreInfo(
            name="local",
            mode="local",
            description="Built-in NumPy cosine-similarity store with portable SQLite .knowledge persistence.",
            install_extra=None,
            env_vars=[],
            installed=True,
        ),
        VectorStoreInfo(
            name="qdrant",
            mode="local & remote",
            description="Qdrant local disk, in-memory, or Qdrant Cloud.",
            install_extra="easy-knowledge-rag[qdrant]",
            env_vars=["QDRANT_URL", "QDRANT_API_KEY"],
            installed=_is_module_available("qdrant_client"),
        ),
        VectorStoreInfo(
            name="chroma",
            mode="local",
            description="ChromaDB ephemeral or persistent local directory.",
            install_extra="easy-knowledge-rag[chroma]",
            env_vars=["RAG_PERSIST_DIR"],
            installed=_is_module_available("chromadb"),
        ),
        VectorStoreInfo(
            name="pgvector",
            mode="remote / self-hosted",
            description="PostgreSQL with the pgvector extension.",
            install_extra="easy-knowledge-rag[pgvector]",
            env_vars=["PGVECTOR_CONNECTION_STRING"],
            installed=_is_module_available("psycopg") and _is_module_available("pgvector"),
        ),
        VectorStoreInfo(
            name="pinecone",
            mode="remote",
            description="Pinecone managed serverless or pod vector index.",
            install_extra="easy-knowledge-rag[pinecone]",
            env_vars=["PINECONE_API_KEY", "PINECONE_INDEX_NAME", "PINECONE_INDEX_HOST"],
            installed=_is_module_available("pinecone"),
        ),
        VectorStoreInfo(
            name="weaviate",
            mode="local & remote",
            description="Weaviate local Docker or Weaviate Cloud.",
            install_extra="easy-knowledge-rag[weaviate]",
            env_vars=["WEAVIATE_URL", "WEAVIATE_API_KEY"],
            installed=_is_module_available("weaviate"),
        ),
        VectorStoreInfo(
            name="milvus",
            mode="local & remote",
            description="Milvus Lite local file, Milvus Server, or Zilliz Cloud.",
            install_extra="easy-knowledge-rag[milvus]",
            env_vars=["MILVUS_URI", "MILVUS_TOKEN"],
            installed=_is_module_available("pymilvus"),
        ),
    ]
    for custom_name in sorted(_CUSTOM_VECTOR_STORES):
        builtins.append(
            VectorStoreInfo(
                name=custom_name,
                mode="custom",
                description="User-registered custom VectorStore adapter.",
                install_extra=None,
                env_vars=[],
                installed=True,
            )
        )
    return builtins


def create_vector_store(config: EasyRAGConfig) -> VectorStore:
    """Create a VectorStore adapter from an EasyRAGConfig instance."""
    store_type = config.vector_store

    if store_type in _CUSTOM_VECTOR_STORES:
        return _CUSTOM_VECTOR_STORES[store_type](config)

    if store_type == "local":
        return LocalVectorStore(collection_name=config.collection_name)

    if store_type == "qdrant":
        from easy_rag.vectorstores.qdrant import QdrantVectorStore

        api_key = config.qdrant_api_key.get_secret_value() if config.qdrant_api_key else None
        return QdrantVectorStore(
            collection_name=config.collection_name,
            url=config.qdrant_url,
            api_key=api_key,
            path=config.persist_directory,
        )

    if store_type == "chroma":
        from easy_rag.vectorstores.chroma import ChromaVectorStore

        return ChromaVectorStore(
            collection_name=config.collection_name,
            persist_directory=config.persist_directory,
        )

    if store_type == "pgvector":
        from easy_rag.vectorstores.pgvector import PgVectorStore

        conn_str = (
            config.pgvector_connection_string.get_secret_value()
            if config.pgvector_connection_string
            else None
        )
        return PgVectorStore(
            collection_name=config.collection_name,
            connection_string=conn_str,
        )

    if store_type == "pinecone":
        from easy_rag.vectorstores.pinecone import PineconeVectorStore

        api_key = config.pinecone_api_key.get_secret_value() if config.pinecone_api_key else None
        return PineconeVectorStore(
            collection_name=config.collection_name,
            api_key=api_key,
            index_name=config.pinecone_index_name,
            index_host=config.pinecone_index_host,
        )

    if store_type == "weaviate":
        from easy_rag.vectorstores.weaviate import WeaviateVectorStore

        api_key = config.weaviate_api_key.get_secret_value() if config.weaviate_api_key else None
        return WeaviateVectorStore(
            collection_name=config.collection_name,
            url=config.weaviate_url,
            api_key=api_key,
        )

    if store_type == "milvus":
        from easy_rag.vectorstores.milvus import MilvusVectorStore

        token = config.milvus_token.get_secret_value() if config.milvus_token else None
        return MilvusVectorStore(
            collection_name=config.collection_name,
            uri=config.milvus_uri or config.persist_directory,
            token=token,
        )

    raise ConfigurationError(f"Unsupported vector store: '{store_type}'.")


__all__ = [
    "CollectionConfig",
    "LocalVectorStore",
    "VectorRecord",
    "VectorStore",
    "VectorStoreInfo",
    "create_vector_store",
    "list_vector_stores",
    "register_vector_store",
]
