"""Paragraph-based chunker."""

from __future__ import annotations

from easy_rag.chunking.base import BaseChunker
from easy_rag.chunking.recursive import RecursiveChunker


class ParagraphChunker(BaseChunker):
    """Groups paragraphs up to chunk_size, falling back to recursive splitting for long ones."""

    def split_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []

        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        fallback = RecursiveChunker(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for para in paragraphs:
            if len(para) > self.chunk_size:
                if current:
                    chunks.append("\n\n".join(current))
                    current = []
                    current_len = 0
                chunks.extend(fallback.split_text(para))
                continue

            added = len(para) if not current else len(para) + 2
            if current and current_len + added > self.chunk_size:
                chunks.append("\n\n".join(current))
                current = [para]
                current_len = len(para)
            else:
                current.append(para)
                current_len += added

        if current:
            chunks.append("\n\n".join(current))
        return chunks
