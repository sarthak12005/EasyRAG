"""Pure-Python BM25 keyword index and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from easy_rag.models.search_result import SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    return _TOKEN_RE.findall(text.lower())


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class _BM25Entry:
    __slots__ = ("chunk_id", "document_id", "text", "metadata", "term_counts", "length")

    def __init__(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        metadata: dict[str, Any],
        tokens: list[str],
    ) -> None:
        self.chunk_id = chunk_id
        self.document_id = document_id
        self.text = text
        self.metadata = metadata
        self.term_counts = Counter(tokens)
        self.length = len(tokens)


class BM25Index:
    """Zero-dependency in-memory BM25 keyword index for hybrid retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._entries: dict[str, _BM25Entry] = {}
        self._doc_freq: Counter[str] = Counter()
        self._total_length = 0

    def add(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or replace a chunk in the BM25 index."""
        if chunk_id in self._entries:
            self.remove([chunk_id])
        tokens = tokenize(text)
        entry = _BM25Entry(
            chunk_id=chunk_id,
            document_id=document_id,
            text=text,
            metadata=dict(metadata or {}),
            tokens=tokens,
        )
        self._entries[chunk_id] = entry
        self._total_length += entry.length
        for term in entry.term_counts:
            self._doc_freq[term] += 1

    def remove(self, chunk_ids: list[str]) -> int:
        """Remove chunks by ID from the BM25 index."""
        removed = 0
        for cid in chunk_ids:
            entry = self._entries.pop(cid, None)
            if entry is None:
                continue
            self._total_length -= entry.length
            for term in entry.term_counts:
                self._doc_freq[term] -= 1
                if self._doc_freq[term] <= 0:
                    del self._doc_freq[term]
            removed += 1
        return removed

    def remove_by_document_id(self, document_id: str) -> int:
        """Remove all chunks belonging to a document ID."""
        to_remove = [
            cid for cid, entry in self._entries.items() if entry.document_id == document_id
        ]
        return self.remove(to_remove)

    def count(self) -> int:
        return len(self._entries)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Score indexed chunks using Okapi BM25 and return top-k hits."""
        if top_k <= 0 or not self._entries:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        n_docs = len(self._entries)
        avgdl = self._total_length / n_docs if n_docs > 0 else 1.0
        scored: list[tuple[float, _BM25Entry]] = []

        for entry in self._entries.values():
            if not _matches_filters(entry.metadata, filters):
                continue
            score = 0.0
            for term in query_tokens:
                tf = entry.term_counts.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (entry.length / avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0 and (score_threshold is None or score >= score_threshold):
                scored.append((score, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchResult(
                chunk_id=entry.chunk_id,
                document_id=entry.document_id,
                text=entry.text,
                score=float(score),
                metadata=dict(entry.metadata),
            )
            for score, entry in scored[:top_k]
        ]


def reciprocal_rank_fusion(
    dense_results: list[SearchResult],
    keyword_results: list[SearchResult],
    top_k: int = 5,
    *,
    k: int = 60,
    dense_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[SearchResult]:
    """Combine dense and keyword result lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    items: dict[str, SearchResult] = {}

    for rank, res in enumerate(dense_results, start=1):
        scores[res.chunk_id] = scores.get(res.chunk_id, 0.0) + dense_weight / (k + rank)
        items.setdefault(res.chunk_id, res)

    for rank, res in enumerate(keyword_results, start=1):
        scores[res.chunk_id] = scores.get(res.chunk_id, 0.0) + keyword_weight / (k + rank)
        items.setdefault(res.chunk_id, res)

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
    return [
        items[cid].model_copy(update={"score": float(fused_score)})
        for cid, fused_score in ranked
    ]
