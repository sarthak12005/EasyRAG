"""PDF document loader using PyMuPDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class PDFLoader(BaseLoader):
    """Loader for PDF (.pdf) files preserving 1-indexed page numbers."""

    supported_extensions = (".pdf",)

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        try:
            import pymupdf
        except ImportError as exc:
            raise DocumentLoadError(
                "PyMuPDF is required for PDF loading. Install it with: pip install pymupdf"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())
        documents: list[Document] = []

        try:
            with pymupdf.open(path) as pdf:
                total_pages = len(pdf)
                for page_idx in range(total_pages):
                    page = pdf[page_idx]
                    text = normalize_text(page.get_text("text"))
                    if not text:
                        continue
                    page_num = page_idx + 1
                    doc_meta = self._base_metadata(path, "pdf", checksum, metadata)
                    doc_meta["page"] = page_num
                    doc_meta["total_pages"] = total_pages
                    doc = Document(
                        id=doc_id,
                        text=text,
                        metadata=doc_meta,
                        checksum=checksum,
                    )
                    doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
                    documents.append(doc)
        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse PDF '{path}': {exc}") from exc

        return documents
