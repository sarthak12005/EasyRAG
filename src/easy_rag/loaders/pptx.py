"""PowerPoint presentation loader (.pptx) using python-pptx."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import ConfigurationError, DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class PPTXLoader(BaseLoader):
    """Loader for PowerPoint (.pptx) decks preserving slide numbers and speaker notes."""

    supported_extensions = (".pptx",)

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        try:
            from pptx import Presentation
        except ImportError as exc:
            raise ConfigurationError(
                "PPTX loading requires 'python-pptx'. "
                "Install it with: pip install 'easy-knowledge-rag[office]'"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        doc_id = stable_document_id(path.resolve())
        documents: list[Document] = []

        try:
            prs = Presentation(str(path))
            total_slides = len(prs.slides)
            for slide_num, slide in enumerate(prs.slides, start=1):
                parts: list[str] = []
                for shape in slide.shapes:
                    if getattr(shape, "has_text_frame", False) and shape.text_frame.text:
                        cleaned = shape.text_frame.text.strip()
                        if cleaned:
                            parts.append(cleaned)
                    if getattr(shape, "has_table", False):
                        for row in shape.table.rows:
                            cells = [c.text.strip() for c in row.cells if c.text.strip()]
                            if cells:
                                parts.append(" | ".join(cells))

                if getattr(slide, "has_notes_slide", False):
                    notes_frame = slide.notes_slide.notes_text_frame
                    if notes_frame and notes_frame.text and notes_frame.text.strip():
                        parts.append(f"Speaker Notes: {notes_frame.text.strip()}")

                text = normalize_text("\n\n".join(parts))
                if not text:
                    continue

                doc_meta = self._base_metadata(path, "pptx", checksum, metadata)
                doc_meta["slide"] = slide_num
                doc_meta["total_slides"] = total_slides
                doc = Document(
                    id=doc_id,
                    text=text,
                    metadata=doc_meta,
                    checksum=checksum,
                )
                doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
                documents.append(doc)
        except (ConfigurationError, DocumentLoadError):
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse PPTX '{path}': {exc}") from exc

        return documents
