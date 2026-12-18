"""Google Gemini embedding provider."""

from __future__ import annotations

import os
from typing import Any

from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.exceptions import ConfigurationError, EmbeddingError


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Cloud embedding provider using the official ``google-genai`` SDK."""

    def __init__(
        self,
        model_name: str = "text-embedding-004",
        api_key: str | None = None,
        batch_size: int = 50,
        cache_enabled: bool = True,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model_name=model_name,
            batch_size=batch_size,
            cache_enabled=cache_enabled,
            max_retries=max_retries,
        )
        self._api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self._api_key:
            raise ConfigurationError(
                "Gemini embedding provider requires GEMINI_API_KEY (or GOOGLE_API_KEY) to be set."
            )
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except ImportError as exc:
            raise ConfigurationError(
                "Gemini embeddings require the 'google-genai' package. "
                "Install it with: pip install 'easy-knowledge-rag[gemini]'"
            ) from exc
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self.model_name,
                contents=texts,
            )
            return [list(emb.values) for emb in response.embeddings]
        except Exception as exc:
            raise EmbeddingError(f"Gemini embedding request failed: {type(exc).__name__}") from exc
