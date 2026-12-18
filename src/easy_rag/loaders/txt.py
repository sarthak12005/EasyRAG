"""Plain text document loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class TextLoader(BaseLoader):
    """Loader for plain text (.txt) files."""

    supported_extensions = (".txt",)

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        raw_text = self._read_text(path)
        text = normalize_text(raw_text)
        if not text:
            return []
        doc_id = stable_document_id(path.resolve())
        doc_meta = self._base_metadata(path, "txt", checksum, metadata)
        doc_meta["ingestion_timestamp"] = None  # populated or kept in Document.created_at
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]

    @staticmethod
    def _read_text(path: Path) -> str:
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
            except OSError as exc:
                raise DocumentLoadError(f"Unable to read text file '{path}': {exc}") from exc
        raise DocumentLoadError(f"Unable to decode text file '{path}' with supported encodings.")
