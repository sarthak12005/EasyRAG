"""Sentence-based chunker."""

from __future__ import annotations

import re

from easy_rag.chunking.base import BaseChunker
from easy_rag.chunking.recursive import RecursiveChunker

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SentenceChunker(BaseChunker):
    """Splits text on sentence boundaries and groups sentences up to chunk_size."""

    def split_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        fallback = RecursiveChunker(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            if len(sentence) > self.chunk_size:
                if current:
                    chunks.append(" ".join(current))
                    current = []
                    current_len = 0
                chunks.extend(fallback.split_text(sentence))
                continue

            added = len(sentence) if not current else len(sentence) + 1
            if current and current_len + added > self.chunk_size:
                chunks.append(" ".join(current))
                # Overlap last sentences that fit within chunk_overlap
                overlap: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    extra = len(prev) if not overlap else len(prev) + 1
                    if overlap_len + extra > self.chunk_overlap:
                        break
                    overlap.insert(0, prev)
                    overlap_len += extra
                current = [*overlap, sentence]
                current_len = len(" ".join(current))
            else:
                current.append(sentence)
                current_len += added

        if current:
            chunks.append(" ".join(current))
        return chunks
