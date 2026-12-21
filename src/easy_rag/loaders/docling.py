"""Optional Docling document intelligence loader for complex layouts and tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import ConfigurationError, DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class DoclingLoader(BaseLoader):
    """Advanced layout- and table-aware loader powered by Docling.

    Exports documents as structured Markdown, preserving tables and multi-column
    reading order. Install with: ``pip install 'easy-knowledge-rag[docling]'``.
    """

    supported_extensions = (".pdf", ".docx", ".pptx", ".html", ".htm")

    def __init__(self, converter: Any = None) -> None:
        self._converter = converter

    def _get_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise ConfigurationError(
                "DoclingLoader requires 'docling'. "
                "Install it with: pip install 'easy-knowledge-rag[docling]'"
            ) from exc
        self._converter = DocumentConverter()
        return self._converter

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())
        converter = self._get_converter()

        try:
            result = converter.convert(str(path))
            markdown = result.document.export_to_markdown()
            text = normalize_text(str(markdown))
        except (ConfigurationError, DocumentLoadError):
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Docling failed to convert '{path}': {exc}") from exc

        if not text:
            return []

        doc_meta = self._base_metadata(path, path.suffix.lstrip(".").lower() or "docling", checksum, metadata)
        doc_meta["parser"] = "docling"
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
