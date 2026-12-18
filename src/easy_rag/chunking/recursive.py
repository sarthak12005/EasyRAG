"""Recursive text splitter preserving natural boundaries."""

from __future__ import annotations

from easy_rag.chunking.base import BaseChunker


class RecursiveChunker(BaseChunker):
    """Recursively splits text on paragraph, line, sentence, and word boundaries."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.separators = separators or self.DEFAULT_SEPARATORS

    def split_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        return self._split_recursive(cleaned, self.separators)

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            return self._hard_split(text)

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return self._hard_split(text)

        if sep not in text:
            return self._split_recursive(text, remaining_seps)

        raw_parts = text.split(sep)
        pieces: list[str] = []
        for idx, part in enumerate(raw_parts):
            candidate = part + sep if (sep == ". " and idx < len(raw_parts) - 1) else part
            candidate = candidate.strip()
            if not candidate:
                continue
            if len(candidate) > self.chunk_size:
                pieces.extend(self._split_recursive(candidate, remaining_seps))
            else:
                pieces.append(candidate)

        return self._merge_pieces(pieces, joiner=" " if sep in (" ", ". ") else "\n")

    def _merge_pieces(self, pieces: list[str], joiner: str) -> list[str]:
        if not pieces:
            return []
        merged: list[str] = []
        current: list[str] = []
        current_len = 0

        for piece in pieces:
            piece_len = len(piece)
            added_len = piece_len if not current else piece_len + len(joiner)
            if current and current_len + added_len > self.chunk_size:
                chunk_text = joiner.join(current).strip()
                if chunk_text:
                    merged.append(chunk_text)
                # Build overlap tail from current pieces
                overlap_parts: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    extra = len(prev) if not overlap_parts else len(prev) + len(joiner)
                    if overlap_len + extra > self.chunk_overlap:
                        break
                    overlap_parts.insert(0, prev)
                    overlap_len += extra
                current = overlap_parts
                current_len = overlap_len

            current.append(piece)
            current_len = len(joiner.join(current))

        if current:
            chunk_text = joiner.join(current).strip()
            if chunk_text:
                merged.append(chunk_text)
        return merged

    def _hard_split(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        out: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            piece = text[start:end].strip()
            if piece:
                out.append(piece)
            if end >= len(text):
                break
            start += step
        return out
