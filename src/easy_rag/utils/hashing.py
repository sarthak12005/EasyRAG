"""Deterministic hashing and ID generation utilities."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

_CHUNK_READ_BYTES = 65_536
_EASY_RAG_NAMESPACE = uuid.UUID("7f3b9a20-4c1e-4d8a-9b5f-1e2d3c4b5a60")


def compute_file_checksum(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using bounded-memory streaming."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_READ_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_text_checksum(text: str) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_document_id(source: str | Path) -> str:
    """Generate a deterministic, URL-safe document ID from a source identifier."""
    if isinstance(source, Path):
        normalized = str(source.resolve()).replace("\\", "/")
    else:
        normalized = str(source).replace("\\", "/")
    return str(uuid.uuid5(_EASY_RAG_NAMESPACE, f"doc:{normalized}"))


def stable_chunk_id(document_id: str, index: int, text: str) -> str:
    """Generate a deterministic UUIDv5 chunk ID from document ID, index, and content.

    Using UUIDv5 ensures compatibility with vector stores like Qdrant that require
    UUID or integer point IDs, while remaining 100% deterministic for identical content.
    """
    text_hash = compute_text_checksum(text)
    return str(uuid.uuid5(_EASY_RAG_NAMESPACE, f"chunk:{document_id}:{index}:{text_hash}"))
