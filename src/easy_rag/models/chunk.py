"""Chunk data model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Represents a text chunk derived from a Document.

    Attributes:
        id: Stable deterministic chunk identifier.
        document_id: Identifier of the parent document.
        text: Chunk text content.
        index: Zero-based position of the chunk within the document.
        metadata: Inherited and chunk-specific metadata.
        embedding: Optional embedding vector.
    """

    id: str
    document_id: str
    text: str
    index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
