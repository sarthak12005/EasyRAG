"""Base chunking interface and shared chunk creation helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from easy_rag.models.chunk import Chunk
from easy_rag.models.document import Document
from easy_rag.utils.hashing import stable_chunk_id
from easy_rag.utils.validation import validate_chunk_params


class BaseChunker(ABC):
    """Abstract base class for text chunking strategies."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        validate_chunk_params(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split raw text into non-empty string pieces."""

    def chunk(self, document: Document, start_index: int = 0) -> list[Chunk]:
        """Split a Document into Chunk objects preserving metadata and deterministic IDs."""
        if not document.text or not document.text.strip():
            return []

        pieces = [p.strip() for p in self.split_text(document.text) if p and p.strip()]
        chunks: list[Chunk] = []
        for offset, piece in enumerate(pieces):
            idx = start_index + offset
            chunk_meta = dict(document.metadata)
            chunk_meta["chunk_index"] = idx
            chunk_id = stable_chunk_id(document.id, idx, piece)
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document.id,
                    text=piece,
                    index=idx,
                    metadata=chunk_meta,
                )
            )
        return chunks
