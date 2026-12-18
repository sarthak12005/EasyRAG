"""Document data model."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """Represents an ingested source document or page segment.

    Attributes:
        id: Stable deterministic document identifier.
        text: Extracted and normalized text content.
        metadata: Associated metadata (filename, source_path, page, etc.).
        checksum: SHA-256 hex digest of the source content or file.
        created_at: UTC timestamp when the document was loaded.
    """

    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    checksum: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
