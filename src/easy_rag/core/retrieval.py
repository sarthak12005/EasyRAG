"""Semantic retrieval engine."""

from __future__ import annotations

from typing import Any

from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.exceptions import RetrievalError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import VectorStore


class RetrievalEngine:
    """Handles query embedding and vector-store similarity search."""

    def __init__(self, embedder: EmbeddingProvider, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Embed query text and retrieve top-k matching chunks."""
        if not query or not query.strip():
            raise RetrievalError("Search query cannot be empty.")
        if top_k <= 0:
            raise RetrievalError(f"top_k must be positive, got {top_k}.")
        if self.vector_store.count() == 0:
            return []

        query_vector = self.embedder.embed_query(query)
        return self.vector_store.search(
            vector=query_vector,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold,
        )

    async def asearch(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Asynchronously embed query text and retrieve top-k matching chunks."""
        if not query or not query.strip():
            raise RetrievalError("Search query cannot be empty.")
        if top_k <= 0:
            raise RetrievalError(f"top_k must be positive, got {top_k}.")
        if await self.vector_store.acount() == 0:
            return []

        query_vector = await self.embedder.aembed_query(query)
        return await self.vector_store.asearch(
            vector=query_vector,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold,
        )
