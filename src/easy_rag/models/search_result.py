"""Search result data model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """Represents a single semantic search hit.

    Attributes:
        chunk_id: Identifier of the matched chunk.
        document_id: Identifier of the source document.
        text: Matched chunk text.
        score: Similarity score (higher is more similar; backend-dependent scale).
        metadata: Metadata associated with the chunk and source document.
    """

    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
