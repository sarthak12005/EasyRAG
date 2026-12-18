"""Fixed-size character window chunker."""

from __future__ import annotations

from easy_rag.chunking.base import BaseChunker


class FixedSizeChunker(BaseChunker):
    """Splits text into fixed-size character windows with configurable overlap."""

    def split_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        start = 0
        while start < len(cleaned):
            end = start + self.chunk_size
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(cleaned):
                break
            start += step
        return chunks
