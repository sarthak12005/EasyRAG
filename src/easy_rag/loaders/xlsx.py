"""Excel spreadsheet loader (.xlsx, .xlsm) using openpyxl."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import ConfigurationError, DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class XLSXLoader(BaseLoader):
    """Loader for Excel (.xlsx, .xlsm) workbooks preserving sheet names and row context.

    Uses ``read_only=True, data_only=True`` for bounded memory usage on large workbooks.
    """

    supported_extensions = (".xlsx", ".xlsm")

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        try:
            import openpyxl
        except ImportError as exc:
            raise ConfigurationError(
                "XLSX loading requires 'openpyxl'. "
                "Install it with: pip install 'easy-knowledge-rag[office]'"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())
        documents: list[Document] = []

        try:
            workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
            try:
                for sheet_idx, sheet_name in enumerate(workbook.sheetnames, start=1):
                    ws = workbook[sheet_name]
                    rows_text: list[str] = []
                    headers: list[str] | None = None
                    row_count = 0

                    for row in ws.iter_rows(values_only=True):
                        values = ["" if cell is None else str(cell).strip() for cell in row]
                        if not any(values):
                            continue
                        row_count += 1
                        if headers is None:
                            headers = [v if v else f"col_{i + 1}" for i, v in enumerate(values)]
                            continue
                        pairs = [
                            f"{headers[i] if i < len(headers) else f'col_{i + 1}'}: {val}"
                            for i, val in enumerate(values)
                            if val
                        ]
                        if pairs:
                            rows_text.append(", ".join(pairs))

                    if headers is not None and not rows_text:
                        rows_text.append(" | ".join(h for h in headers if h))

                    text = normalize_text("\n".join(rows_text))
                    if not text:
                        continue

                    doc_meta = self._base_metadata(path, "xlsx", checksum, metadata)
                    doc_meta["sheet_name"] = sheet_name
                    doc_meta["sheet_index"] = sheet_idx
                    doc_meta["row_count"] = row_count
                    doc = Document(
                        id=doc_id,
                        text=text,
                        metadata=doc_meta,
                        checksum=checksum,
                    )
                    doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
                    documents.append(doc)
            finally:
                workbook.close()
        except (ConfigurationError, DocumentLoadError):
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse XLSX '{path}': {exc}") from exc

        return documents
