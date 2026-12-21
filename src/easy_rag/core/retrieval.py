"""Semantic, keyword (BM25), and hybrid retrieval engine."""

from __future__ import annotations

import time
from typing import Any, Literal

from easy_rag.core.bm25 import BM25Index, reciprocal_rank_fusion
from easy_rag.core.monitoring import RAGMonitor, TelemetryEvent
from easy_rag.core.reranking import BaseReranker
from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.exceptions import ConfigurationError, RetrievalError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import VectorStore

SearchMode = Literal["dense", "keyword", "hybrid"]


class RetrievalEngine:
    """Handles dense, BM25 keyword, and hybrid RRF retrieval with optional reranking."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        *,
        bm25_index: BM25Index | None = None,
        reranker: BaseReranker | None = None,
        monitor: RAGMonitor | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.monitor = monitor

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        *,
        mode: SearchMode = "dense",
        rerank: bool = False,
    ) -> list[SearchResult]:
        """Retrieve top-k matching chunks using dense, keyword, or hybrid search."""
        if not query or not query.strip():
            raise RetrievalError("Search query cannot be empty.")
        if top_k <= 0:
            raise RetrievalError(f"top_k must be positive, got {top_k}.")
        if rerank and self.reranker is None:
            raise ConfigurationError(
                "rerank=True requires a reranker (e.g. KnowledgeBase(reranker=CrossEncoderReranker()))."
            )

        t0 = time.perf_counter()
        fetch_k = top_k * 3 if (rerank or mode == "hybrid") else top_k

        try:
            if mode == "keyword":
                if self.bm25_index is None or self.bm25_index.count() == 0:
                    hits: list[SearchResult] = []
                else:
                    hits = self.bm25_index.search(
                        query=query,
                        top_k=fetch_k,
                        filters=filters,
                        score_threshold=score_threshold,
                    )
            elif mode == "hybrid":
                dense_hits: list[SearchResult] = []
                if self.vector_store.count() > 0:
                    qvec = self.embedder.embed_query(query)
                    dense_hits = self.vector_store.search(
                        vector=qvec,
                        top_k=fetch_k,
                        filters=filters,
                        score_threshold=score_threshold,
                    )
                kw_hits: list[SearchResult] = (
                    self.bm25_index.search(
                        query=query,
                        top_k=fetch_k,
                        filters=filters,
                    )
                    if self.bm25_index is not None and self.bm25_index.count() > 0
                    else []
                )
                hits = reciprocal_rank_fusion(dense_hits, kw_hits, top_k=fetch_k)
            else:
                if self.vector_store.count() == 0:
                    hits = []
                else:
                    qvec = self.embedder.embed_query(query)
                    hits = self.vector_store.search(
                        vector=qvec,
                        top_k=fetch_k,
                        filters=filters,
                        score_threshold=score_threshold,
                    )

            if rerank and self.reranker is not None and hits:
                hits = self.reranker.rerank(query=query, results=hits, top_k=top_k)
            else:
                hits = hits[:top_k]

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.monitor is not None:
                self.monitor.record(
                    TelemetryEvent(
                        event_type="search",
                        duration_ms=round(elapsed_ms, 3),
                        status="ok",
                        metadata={"mode": mode, "rerank": rerank, "top_k": top_k},
                    )
                )
            return hits
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.monitor is not None:
                self.monitor.record(
                    TelemetryEvent(
                        event_type="search",
                        duration_ms=round(elapsed_ms, 3),
                        status="error",
                        error_type=type(exc).__name__,
                        metadata={"mode": mode, "rerank": rerank},
                    )
                )
            raise

    async def asearch(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        *,
        mode: SearchMode = "dense",
        rerank: bool = False,
    ) -> list[SearchResult]:
        """Asynchronously retrieve top-k matching chunks without blocking."""
        if not query or not query.strip():
            raise RetrievalError("Search query cannot be empty.")
        if top_k <= 0:
            raise RetrievalError(f"top_k must be positive, got {top_k}.")
        if rerank and self.reranker is None:
            raise ConfigurationError(
                "rerank=True requires a reranker (e.g. AsyncKnowledgeBase(reranker=CrossEncoderReranker()))."
            )

        t0 = time.perf_counter()
        fetch_k = top_k * 3 if (rerank or mode == "hybrid") else top_k

        try:
            if mode == "keyword":
                hits: list[SearchResult] = (
                    self.bm25_index.search(
                        query=query,
                        top_k=fetch_k,
                        filters=filters,
                        score_threshold=score_threshold,
                    )
                    if self.bm25_index is not None and self.bm25_index.count() > 0
                    else []
                )
            elif mode == "hybrid":
                dense_hits: list[SearchResult] = []
                if await self.vector_store.acount() > 0:
                    qvec = await self.embedder.aembed_query(query)
                    dense_hits = await self.vector_store.asearch(
                        vector=qvec,
                        top_k=fetch_k,
                        filters=filters,
                        score_threshold=score_threshold,
                    )
                kw_hits: list[SearchResult] = (
                    self.bm25_index.search(
                        query=query,
                        top_k=fetch_k,
                        filters=filters,
                    )
                    if self.bm25_index is not None and self.bm25_index.count() > 0
                    else []
                )
                hits = reciprocal_rank_fusion(dense_hits, kw_hits, top_k=fetch_k)
            else:
                if await self.vector_store.acount() == 0:
                    hits = []
                else:
                    qvec = await self.embedder.aembed_query(query)
                    hits = await self.vector_store.asearch(
                        vector=qvec,
                        top_k=fetch_k,
                        filters=filters,
                        score_threshold=score_threshold,
                    )

            if rerank and self.reranker is not None and hits:
                hits = await self.reranker.arerank(query=query, results=hits, top_k=top_k)
            else:
                hits = hits[:top_k]

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.monitor is not None:
                self.monitor.record(
                    TelemetryEvent(
                        event_type="search",
                        duration_ms=round(elapsed_ms, 3),
                        status="ok",
                        metadata={"mode": mode, "rerank": rerank, "top_k": top_k},
                    )
                )
            return hits
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.monitor is not None:
                self.monitor.record(
                    TelemetryEvent(
                        event_type="search",
                        duration_ms=round(elapsed_ms, 3),
                        status="error",
                        error_type=type(exc).__name__,
                        metadata={"mode": mode, "rerank": rerank},
                    )
                )
            raise
