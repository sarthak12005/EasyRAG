"""In-memory local vector store powered by NumPy cosine similarity."""

from __future__ import annotations

from typing import Any

import numpy as np

from easy_rag.exceptions import VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore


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


class LocalVectorStore(VectorStore):
    """Zero-dependency local vector store using NumPy cosine similarity.

    Score semantics: cosine similarity in ``[-1.0, 1.0]`` where ``1.0``
    indicates identical vector direction.
    """

    def __init__(self, collection_name: str = "default") -> None:
        self.collection_name = collection_name
        self._dimension: int | None = None
        self._records: dict[str, VectorRecord] = {}
        self._matrix: np.ndarray | None = None
        self._ordered_ids: list[str] = []
        self._dirty = False

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def create_collection(self, config: CollectionConfig) -> None:
        if self._dimension is not None and self._dimension != config.dimension:
            raise VectorStoreError(
                f"Collection '{config.name}' dimension mismatch: "
                f"existing={self._dimension}, requested={config.dimension}."
            )
        self.collection_name = config.name
        self._dimension = config.dimension

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return

        for rec in records:
            vec_len = len(rec.vector)
            if vec_len == 0:
                raise VectorStoreError(f"Record '{rec.id}' has an empty vector.")
            if self._dimension is None:
                self._dimension = vec_len
            elif vec_len != self._dimension:
                raise VectorStoreError(
                    f"Vector dimension mismatch for record '{rec.id}': "
                    f"expected {self._dimension}, got {vec_len}."
                )
            self._records[rec.id] = rec
        self._dirty = True

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0 or not self._records:
            return []
        if self._dimension is not None and len(vector) != self._dimension:
            raise VectorStoreError(
                f"Query vector dimension mismatch: expected {self._dimension}, got {len(vector)}."
            )

        self._rebuild_index_if_needed()
        assert self._matrix is not None

        query_vec = np.asarray(vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm == 0.0:
            return []
        query_unit = query_vec / q_norm

        scores = self._matrix @ query_unit
        sorted_indices = np.argsort(-scores)

        results: list[SearchResult] = []
        for idx in sorted_indices:
            rec_id = self._ordered_ids[int(idx)]
            rec = self._records[rec_id]
            score = float(scores[int(idx)])
            if score_threshold is not None and score < score_threshold:
                break
            if not _matches_filters(rec.metadata, filters):
                continue
            results.append(
                SearchResult(
                    chunk_id=rec.id,
                    document_id=rec.document_id,
                    text=rec.text,
                    score=score,
                    metadata=dict(rec.metadata),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def delete(self, ids: list[str]) -> int:
        deleted = 0
        for rec_id in ids:
            if rec_id in self._records:
                del self._records[rec_id]
                deleted += 1
        if deleted:
            self._dirty = True
        return deleted

    def delete_by_document_id(self, document_id: str) -> int:
        to_delete = [
            rec_id for rec_id, rec in self._records.items() if rec.document_id == document_id
        ]
        return self.delete(to_delete)

    def count(self) -> int:
        return len(self._records)

    def all_records(self) -> list[VectorRecord]:
        """Return all stored VectorRecord objects (used for portable persistence)."""
        return list(self._records.values())

    def _rebuild_index_if_needed(self) -> None:
        if not self._dirty and self._matrix is not None:
            return
        if not self._records:
            self._ordered_ids = []
            self._matrix = None
            self._dirty = False
            return

        self._ordered_ids = list(self._records.keys())
        mat = np.asarray(
            [self._records[rid].vector for rid in self._ordered_ids],
            dtype=np.float32,
        )
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._matrix = mat / norms
        self._dirty = False
