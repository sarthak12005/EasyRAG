"""Optional OCR image loader using Pillow and pytesseract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import ConfigurationError, DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


def ocr_pil_image(image: Any) -> str:
    """Run Tesseract OCR on a PIL Image object."""
    try:
        import pytesseract
    except ImportError as exc:
        raise ConfigurationError(
            "OCR requires 'pytesseract' and 'pillow'. "
            "Install them with: pip install 'easy-knowledge-rag[ocr]'"
        ) from exc

    try:
        raw_text = pytesseract.image_to_string(image)
        return normalize_text(str(raw_text))
    except Exception as exc:
        raise DocumentLoadError(f"OCR extraction failed: {exc}") from exc


class ImageOCRLoader(BaseLoader):
    """Loader for standalone image files (.png, .jpg, .jpeg, .tiff, .tif) via OCR."""

    supported_extensions = (".png", ".jpg", ".jpeg", ".tiff", ".tif")

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ConfigurationError(
                "Image OCR loading requires 'pillow' and 'pytesseract'. "
                "Install them with: pip install 'easy-knowledge-rag[ocr]'"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())

        try:
            with Image.open(path) as img:
                text = ocr_pil_image(img)
        except (ConfigurationError, DocumentLoadError):
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Failed to read image '{path}': {exc}") from exc

        if not text:
            return []

        doc_meta = self._base_metadata(path, "image", checksum, metadata)
        doc_meta["ocr_applied"] = True
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
