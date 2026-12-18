"""OpenAI embedding provider."""

from __future__ import annotations

import os
from typing import Any

from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.exceptions import ConfigurationError, EmbeddingError
from easy_rag.utils.validation import validate_embedding_dimensions


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Cloud embedding provider using the official OpenAI Python SDK."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        batch_size: int = 100,
        cache_enabled: bool = True,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model_name=model_name,
            batch_size=batch_size,
            cache_enabled=cache_enabled,
            max_retries=max_retries,
        )
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self._api_key:
            raise ConfigurationError(
                "OpenAI embedding provider requires OPENAI_API_KEY to be set."
            )
        self._client: Any = None
        self._async_client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ConfigurationError(
                "OpenAI embeddings require the 'openai' package. "
                "Install it with: pip install 'easy-knowledge-rag[openai]'"
            ) from exc
        self._client = OpenAI(api_key=self._api_key)
        return self._client

    def _get_async_client(self) -> Any:
        if self._async_client is not None:
            return self._async_client
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ConfigurationError(
                "OpenAI embeddings require the 'openai' package. "
                "Install it with: pip install 'easy-knowledge-rag[openai]'"
            ) from exc
        self._async_client = AsyncOpenAI(api_key=self._api_key)
        return self._async_client

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            response = client.embeddings.create(model=self.model_name, input=texts)
            sorted_data = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in sorted_data]
        except Exception as exc:
            raise EmbeddingError(f"OpenAI embedding request failed: {type(exc).__name__}") from exc

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_async_client()
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                response = await client.embeddings.create(model=self.model_name, input=batch)
                sorted_data = sorted(response.data, key=lambda item: item.index)
                vectors = [list(item.embedding) for item in sorted_data]
                self._dimension = validate_embedding_dimensions(
                    vectors, expected_dim=self._dimension
                )
                results.extend(vectors)
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Async OpenAI embedding request failed: {type(exc).__name__}"
                ) from exc
        return results
