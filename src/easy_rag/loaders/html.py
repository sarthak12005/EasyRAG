"""HTML document loader using BeautifulSoup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.loaders.txt import TextLoader
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


class HTMLLoader(BaseLoader):
    """Loader for HTML (.html, .htm) files."""

    supported_extensions = (".html", ".htm")

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise DocumentLoadError(
                "beautifulsoup4 is required for HTML loading. "
                "Install it with: pip install beautifulsoup4"
            ) from exc

        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        raw_html = TextLoader._read_text(path)

        try:
            soup = BeautifulSoup(raw_html, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else None
            text = normalize_text(soup.get_text(separator="\n"))
        except Exception as exc:
            raise DocumentLoadError(f"Failed to parse HTML '{path}': {exc}") from exc

        if not text:
            return []

        doc_id = stable_document_id(path.resolve())
        doc_meta = self._base_metadata(path, "html", checksum, metadata)
        if title:
            doc_meta.setdefault("title", title)
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
