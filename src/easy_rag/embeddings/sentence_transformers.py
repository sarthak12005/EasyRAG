"""Local Sentence Transformers embedding provider."""

from __future__ import annotations

from typing import Any

from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.exceptions import ConfigurationError, EmbeddingError
from easy_rag.utils.logging import get_logger

logger = get_logger("easy_rag.embeddings.sentence_transformers")


class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    """Local embedding provider powered by ``sentence-transformers``.

    Note: The first time a model is used, ``sentence-transformers`` will download
    the model weights from Hugging Face Hub if they are not already cached locally.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        cache_enabled: bool = True,
        device: str | None = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            batch_size=batch_size,
            cache_enabled=cache_enabled,
        )
        self.device = device
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigurationError(
                "Local embeddings require 'sentence-transformers'. "
                "Install it with: pip install 'easy-knowledge-rag[local]'"
            ) from exc

        logger.info(
            "Loading local SentenceTransformer model '%s' "
            "(will download from Hugging Face Hub if not cached).",
            self.model_name,
        )
        try:
            kwargs: dict[str, Any] = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
            dim = (
                self._model.get_embedding_dimension()
                if hasattr(self._model, "get_embedding_dimension")
                else self._model.get_sentence_embedding_dimension()
            )
            if isinstance(dim, int) and dim > 0:
                self._dimension = dim
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
            ) from exc
        return self._model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        try:
            embeddings = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in embeddings]
        except Exception as exc:
            raise EmbeddingError(f"SentenceTransformer encoding failed: {exc}") from exc
