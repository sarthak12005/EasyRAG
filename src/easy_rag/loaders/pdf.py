"""PDF document loader using PyMuPDF with optional OCR fallback and streaming."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from easy_rag.exceptions import ConfigurationError, DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class PDFLoader(BaseLoader):
    """Loader for PDF (.pdf) files preserving 1-indexed page numbers.

    Supports page-by-page streaming via ``iter_load()`` and optional OCR fallback
    for scanned/image-only pages when ``ocr_enabled=True``.
    """

    supported_extensions = (".pdf",)

    def __init__(self, *, ocr_enabled: bool = False, ocr_dpi: int = 200) -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_dpi = ocr_dpi

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        return list(
            self.iter_load(
                path,
                metadata=metadata,
                max_file_size_bytes=max_file_size_bytes,
            )
        )

    def iter_load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> Iterator[Document]:
        """Yield one Document per non-empty PDF page to keep memory bounded."""
        try:
            import pymupdf
        except ImportError as exc:
            raise DocumentLoadError(
                "PyMuPDF is required for PDF loading. Install it with: pip install pymupdf"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())

        try:
            with pymupdf.open(path) as pdf:
                total_pages = len(pdf)
                for page_idx in range(total_pages):
                    page = pdf[page_idx]
                    text = normalize_text(page.get_text("text"))
                    ocr_applied = False

                    if not text and self.ocr_enabled:
                        text = self._ocr_page(page)
                        ocr_applied = bool(text)

                    if not text:
                        continue

                    page_num = page_idx + 1
                    doc_meta = self._base_metadata(path, "pdf", checksum, metadata)
                    doc_meta["page"] = page_num
                    doc_meta["total_pages"] = total_pages
                    if ocr_applied:
                        doc_meta["ocr_applied"] = True
                    doc = Document(
                        id=doc_id,
                        text=text,
                        metadata=doc_meta,
                        checksum=checksum,
                    )
                    doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
                    yield doc
        except (ConfigurationError, DocumentLoadError):
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse PDF '{path}': {exc}") from exc

    def _ocr_page(self, page: Any) -> str:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ConfigurationError(
                "PDF OCR fallback requires 'pillow' and 'pytesseract'. "
                "Install them with: pip install 'easy-knowledge-rag[ocr]'"
            ) from exc

        from easy_rag.loaders.image import ocr_pil_image

        pixmap = page.get_pixmap(dpi=self.ocr_dpi)
        img_bytes = pixmap.tobytes("png")
        with Image.open(io.BytesIO(img_bytes)) as img:
            return ocr_pil_image(img)
