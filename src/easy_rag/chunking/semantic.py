"""Semantic chunker using sentence embedding similarity."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from easy_rag.chunking.base import BaseChunker
from easy_rag.chunking.sentence import SentenceChunker

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SemanticChunker(BaseChunker):
    """Splits text at semantic topic shifts using adjacent sentence cosine similarity.

    If no ``embed_fn`` is supplied, gracefully falls back to ``SentenceChunker``.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        similarity_threshold: float = 0.55,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold

    def split_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if self.embed_fn is None:
            return SentenceChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            ).split_text(cleaned)

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        if len(sentences) <= 1:
            return SentenceChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            ).split_text(cleaned)

        vectors = np.asarray(self.embed_fn(sentences), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        unit_vectors = vectors / norms

        groups: list[list[str]] = [[sentences[0]]]
        for idx in range(1, len(sentences)):
            sim = float(np.dot(unit_vectors[idx - 1], unit_vectors[idx]))
            candidate_text = " ".join([*groups[-1], sentences[idx]])
            if sim < self.similarity_threshold or len(candidate_text) > self.chunk_size:
                groups.append([sentences[idx]])
            else:
                groups[-1].append(sentences[idx])

        return [" ".join(group) for group in groups if group]
