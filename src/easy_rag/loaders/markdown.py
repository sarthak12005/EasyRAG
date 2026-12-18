"""Markdown document loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.loaders.txt import TextLoader
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class MarkdownLoader(BaseLoader):
    """Loader for Markdown (.md, .markdown) files."""

    supported_extensions = (".md", ".markdown")

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        raw_text = TextLoader._read_text(path)
        text = normalize_text(raw_text)
        if not text:
            return []
        doc_id = stable_document_id(path.resolve())
        doc_meta = self._base_metadata(path, "markdown", checksum, metadata)
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
