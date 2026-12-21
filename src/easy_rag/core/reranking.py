"""Reranking interfaces and optional CrossEncoder reranker."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from easy_rag.exceptions import ConfigurationError, RetrievalError
from easy_rag.models.search_result import SearchResult


class BaseReranker(ABC):
    """Abstract base class for second-stage retrieval rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Rerank candidate SearchResult items against the query."""

    async def arerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Asynchronously rerank candidates without blocking the event loop."""
        return await asyncio.to_thread(self.rerank, query, results, top_k)


class CrossEncoderReranker(BaseReranker):
    """Optional reranker powered by ``sentence_transformers.CrossEncoder``.

    Requires ``easy-knowledge-rag[local]`` (``sentence-transformers``).
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = model

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ConfigurationError(
                "CrossEncoderReranker requires 'sentence-transformers'. "
                "Install it with: pip install 'easy-knowledge-rag[local]'"
            ) from exc
        try:
            kwargs: dict[str, Any] = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = CrossEncoder(self.model_name, **kwargs)
        except Exception as exc:
            raise RetrievalError(
                f"Failed to load CrossEncoder model '{self.model_name}': {type(exc).__name__}"
            ) from exc
        return self._model

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        if not results or top_k <= 0:
            return []
        model = self._get_model()
        pairs = [(query, res.text) for res in results]
        try:
            raw_scores = model.predict(pairs)
        except Exception as exc:
            raise RetrievalError(f"CrossEncoder reranking failed: {type(exc).__name__}") from exc

        scored = sorted(
            zip(results, raw_scores, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]
        return [res.model_copy(update={"score": float(score)}) for res, score in scored]
