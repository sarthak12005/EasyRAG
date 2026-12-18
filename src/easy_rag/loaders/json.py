"""JSON document loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import BaseLoader, normalize_text
from easy_rag.loaders.txt import TextLoader
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


def _flatten_json(obj: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_json(value, full_key))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            full_key = f"{prefix}[{idx}]"
            lines.extend(_flatten_json(item, full_key))
    elif obj is not None:
        text = str(obj).strip()
        if text:
            lines.append(f"{prefix}: {text}" if prefix else text)
    return lines


class JSONLoader(BaseLoader):
    """Loader for JSON (.json) files."""

    supported_extensions = (".json",)

    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        validate_file_readable(path, max_file_size_bytes=max_file_size_bytes)
        checksum = compute_file_checksum(path)
        raw_text = TextLoader._read_text(path)

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise DocumentLoadError(f"Invalid JSON in '{path}': {exc}") from exc

        lines = _flatten_json(data)
        text = normalize_text("\n".join(lines))
        if not text:
            return []

        doc_id = stable_document_id(path.resolve())
        doc_meta = self._base_metadata(path, "json", checksum, metadata)
        doc = Document(id=doc_id, text=text, metadata=doc_meta, checksum=checksum)
        doc.metadata["ingestion_timestamp"] = doc.created_at.isoformat()
        return [doc]
