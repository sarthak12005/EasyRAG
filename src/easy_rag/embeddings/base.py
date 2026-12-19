"""Base embedding provider interface with batching, caching, and retry support."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections import OrderedDict

from easy_rag.exceptions import EmbeddingError
from easy_rag.utils.hashing import compute_text_checksum
from easy_rag.utils.logging import get_logger
from easy_rag.utils.validation import validate_embedding_dimensions

logger = get_logger("easy_rag.embeddings")


class EmbeddingCache:
    """Bounded-size in-memory LRU cache for text embeddings."""

    def __init__(self, max_size: int = 10_000) -> None:
        self._max_size = max_size
        self._store: OrderedDict[str, list[float]] = OrderedDict()

    def get(self, key: str) -> list[float] | None:
        value = self._store.get(key)
        if value is not None:
            self._store.move_to_end(key)
        return value

    def set(self, key: str, vector: list[float]) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = vector
        if len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        cache_enabled: bool = True,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = retry_base_delay
        self._cache = EmbeddingCache() if cache_enabled else None
        self._dimension: int | None = None

    @property
    def dimension(self) -> int | None:
        """Return the embedding vector dimension if known."""
        return self._dimension

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a single batch of texts. Subclasses must implement this."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts with caching, batching, and dimension checks."""
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(texts):
            if self._cache is not None:
                key = self._cache_key(text)
                cached = self._cache.get(key)
                if cached is not None:
                    results[idx] = cached
                    continue
            missing_indices.append(idx)
            missing_texts.append(text)

        if missing_texts:
            computed: list[list[float]] = []
            for start in range(0, len(missing_texts), self.batch_size):
                batch = missing_texts[start : start + self.batch_size]
                batch_vectors = self._embed_with_retry(batch)
                dim = validate_embedding_dimensions(batch_vectors, expected_dim=self._dimension)
                self._dimension = dim
                computed.extend(batch_vectors)

            for idx, text, vec in zip(missing_indices, missing_texts, computed, strict=True):
                results[idx] = vec
                if self._cache is not None:
                    self._cache.set(self._cache_key(text), vec)

        final_vectors = [vec for vec in results if vec is not None]
        if len(final_vectors) != len(texts):
            raise EmbeddingError("Embedding output count did not match input text count.")
        return final_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        if not text or not text.strip():
            raise EmbeddingError("Query text cannot be empty.")
        vectors = self.embed_documents([text])
        return vectors[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Asynchronously embed a list of document texts without blocking the event loop."""
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Asynchronously embed a single query string."""
        return await asyncio.to_thread(self.embed_query, text)

    def _cache_key(self, text: str) -> str:
        return f"{self.model_name}:{compute_text_checksum(text)}"

    def _extract_retry_after(self, exc: Exception) -> float | None:
        """Extract a numeric Retry-After delay (in seconds) from an HTTP/SDK exception if present."""
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if not headers:
            return None
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is None:
            return None
        try:
            delay = float(raw)
        except (TypeError, ValueError):
            return None
        return delay if delay >= 0 else None

    def _embed_with_retry(self, batch: list[str]) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._embed_batch(batch)
            except EmbeddingError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                retry_after = self._extract_retry_after(exc)
                delay = retry_after if retry_after is not None else self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Embedding batch failed (attempt %d/%d): %s. Retrying in %.1fs.",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)
        raise EmbeddingError(
            f"Embedding provider '{self.model_name}' failed after {self.max_retries + 1} attempts: "
            f"{type(last_exc).__name__ if last_exc else 'UnknownError'}"
        ) from last_exc
