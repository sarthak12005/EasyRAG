"""DOCX document loader using python-docx."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class DocxLoader(BaseLoader):
    """Loader for Microsoft Word (.docx) files."""

    supported_extensions = (".docx",)

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        try:
            from docx import Document as WordDocument
        except ImportError as exc:
            raise DocumentLoadError(
                "python-docx is required for DOCX loading. Install it with: pip install python-docx"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())

        try:
            word_doc = WordDocument(str(path))
            parts: list[str] = []
            for para in word_doc.paragraphs:
                if para.text and para.text.strip():
                    parts.append(para.text.strip())
            for table in word_doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            text = normalize_text("\n\n".join(parts))
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse DOCX '{path}': {exc}") from exc

        if not text:
            return []

        doc_meta = self._base_metadata(path, "docx", checksum, metadata)
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
