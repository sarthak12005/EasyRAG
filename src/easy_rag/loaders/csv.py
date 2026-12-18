"""CSV document loader."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class CSVLoader(BaseLoader):
    """Loader for CSV (.csv) files."""

    supported_extensions = (".csv",)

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

        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames:
                    rows = [
                        ", ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
                        for row in reader
                    ]
                else:
                    handle.seek(0)
                    raw_reader = csv.reader(handle)
                    rows = [", ".join(cell.strip() for cell in r if cell.strip()) for r in raw_reader]
            text = normalize_text("\n".join(r for r in rows if r))
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse CSV '{path}': {exc}") from exc

        if not text:
            return []

        doc_meta = self._base_metadata(path, "csv", checksum, metadata)
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
