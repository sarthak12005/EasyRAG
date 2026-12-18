"""Chunking strategies and factory."""

from __future__ import annotations

from typing import Any

from easy_rag.chunking.base import BaseChunker
from easy_rag.chunking.fixed import FixedSizeChunker
from easy_rag.chunking.paragraph import ParagraphChunker
from easy_rag.chunking.recursive import RecursiveChunker
from easy_rag.chunking.semantic import SemanticChunker
from easy_rag.chunking.sentence import SentenceChunker
from easy_rag.exceptions import ChunkingError


def create_chunker(
    strategy: str = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    **kwargs: Any,
) -> BaseChunker:
    """Instantiate a chunker by strategy name."""
    normalized = strategy.lower().strip()
    if normalized == "recursive":
        return RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if normalized == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if normalized == "paragraph":
        return ParagraphChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if normalized == "sentence":
        return SentenceChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if normalized == "semantic":
        return SemanticChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
    raise ChunkingError(
        f"Unknown chunking strategy '{strategy}'. "
        "Supported: recursive, fixed, paragraph, sentence, semantic."
    )


__all__ = [
    "BaseChunker",
    "FixedSizeChunker",
    "ParagraphChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceChunker",
    "create_chunker",
]
