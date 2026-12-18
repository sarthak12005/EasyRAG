"""Embedding provider interfaces and factory."""

from __future__ import annotations

from easy_rag.config import EasyRAGConfig
from easy_rag.embeddings.base import EmbeddingCache, EmbeddingProvider
from easy_rag.embeddings.sentence_transformers import SentenceTransformersEmbeddingProvider
from easy_rag.exceptions import ConfigurationError


def create_embedding_provider(config: EasyRAGConfig) -> EmbeddingProvider:
    """Create an EmbeddingProvider from an EasyRAGConfig instance."""
    provider = config.embedding_provider
    model = config.resolved_embedding_model()

    if provider in ("sentence-transformers", "huggingface"):
        return SentenceTransformersEmbeddingProvider(
            model_name=model,
            batch_size=config.embedding_batch_size,
            cache_enabled=config.embedding_cache_enabled,
        )

    if provider == "openai":
        from easy_rag.embeddings.openai import OpenAIEmbeddingProvider

        api_key = config.openai_api_key.get_secret_value() if config.openai_api_key else None
        return OpenAIEmbeddingProvider(
            model_name=model,
            api_key=api_key,
            batch_size=config.embedding_batch_size,
            cache_enabled=config.embedding_cache_enabled,
        )

    if provider == "gemini":
        from easy_rag.embeddings.gemini import GeminiEmbeddingProvider

        api_key = config.gemini_api_key.get_secret_value() if config.gemini_api_key else None
        return GeminiEmbeddingProvider(
            model_name=model,
            api_key=api_key,
            batch_size=config.embedding_batch_size,
            cache_enabled=config.embedding_cache_enabled,
        )

    raise ConfigurationError(f"Unsupported embedding provider: '{provider}'.")


__all__ = [
    "EmbeddingCache",
    "EmbeddingProvider",
    "SentenceTransformersEmbeddingProvider",
    "create_embedding_provider",
]
