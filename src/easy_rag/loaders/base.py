"""Base document loader interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError, UnsupportedFileFormatError
from easy_rag.models.document import Document
from easy_rag.utils.hashing import compute_file_checksum, stable_document_id
from easy_rag.utils.validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_file_readable


def normalize_text(text: str) -> str:
    """Clean and normalize extracted text while preserving paragraph breaks."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned: list[str] = []
    blank_count = 0
    for line in lines:
        if not line.strip():
            blank_count += 1
            if blank_count <= 2:
                cleaned.append("")
        else:
            blank_count = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


class BaseLoader(ABC):
    """Abstract base class for format-specific document loaders."""

    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def load(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        """Load a file and return one or more Document objects."""

    def _base_metadata(
        self,
        path: Path,
        file_type: str,
        checksum: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved = path.resolve()
        doc_id = stable_document_id(resolved)
        meta: dict[str, Any] = {
            "filename": path.name,
            "source_path": str(resolved),
            "document_id": doc_id,
            "file_type": file_type,
            "checksum": checksum,
        }
        if extra:
            meta.update(extra)
        return meta


class LoaderRegistry:
    """Registry that maps file extensions to BaseLoader implementations."""

    def __init__(self) -> None:
        self._loaders: dict[str, BaseLoader] = {}

    def register(self, loader: BaseLoader) -> None:
        """Register a loader for all of its declared extensions."""
        for ext in loader.supported_extensions:
            self._loaders[ext.lower()] = loader

    def get_loader(self, path: Path) -> BaseLoader:
        """Return the registered loader for a file's extension."""
        ext = path.suffix.lower()
        loader = self._loaders.get(ext)
        if loader is None:
            supported = ", ".join(sorted(self._loaders.keys()))
            raise UnsupportedFileFormatError(
                f"Unsupported file format '{ext or '<none>'}' for '{path.name}'. "
                f"Supported extensions: {supported}"
            )
        return loader

    def is_supported(self, path: Path) -> bool:
        """Return True if the file extension has a registered loader."""
        return path.suffix.lower() in self._loaders

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Return all registered file extensions."""
        return tuple(sorted(self._loaders.keys()))

    def load_file(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        """Validate and load a single file using the appropriate loader."""
        file_path = Path(path)
        validate_file_readable(file_path, max_file_size_bytes=max_file_size_bytes)
        loader = self.get_loader(file_path)
        try:
            return loader.load(
                file_path,
                metadata=metadata,
                max_file_size_bytes=max_file_size_bytes,
            )
        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(
                f"Failed to load '{file_path}': {exc}"
            ) from exc

    def compute_checksum(self, path: str | Path) -> str:
        """Compute the SHA-256 checksum of a file."""
        return compute_file_checksum(Path(path))
