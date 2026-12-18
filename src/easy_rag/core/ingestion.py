"""Document discovery and loading pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from easy_rag.exceptions import DocumentLoadError
from easy_rag.loaders.base import LoaderRegistry
from easy_rag.models.document import Document
from easy_rag.models.ingestion_result import FileIngestionFailure


class IngestionPipeline:
    """Discovers files from paths/directories and extracts Document objects."""

    def __init__(
        self,
        registry: LoaderRegistry,
        max_file_size_bytes: int,
    ) -> None:
        self.registry = registry
        self.max_file_size_bytes = max_file_size_bytes

    def discover_files(
        self,
        sources: str | Path | Sequence[str | Path],
        *,
        recursive: bool = True,
    ) -> tuple[list[Path], list[FileIngestionFailure]]:
        """Resolve file and directory inputs into a list of candidate file paths."""
        if isinstance(sources, (str, Path)):
            source_list: Sequence[str | Path] = [sources]
        else:
            source_list = sources

        files: list[Path] = []
        failures: list[FileIngestionFailure] = []
        seen: set[Path] = set()

        for src in source_list:
            path = Path(src)
            if not path.exists():
                failures.append(
                    FileIngestionFailure(
                        source=str(src),
                        error=f"Path does not exist: '{src}'",
                        error_type="DocumentLoadError",
                    )
                )
                continue

            if path.is_file():
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(resolved)
            elif path.is_dir():
                iterator = path.rglob("*") if recursive else path.glob("*")
                for item in sorted(iterator):
                    if not item.is_file():
                        continue
                    # Skip hidden files/directories (e.g. .git, .DS_Store)
                    if any(part.startswith(".") for part in item.relative_to(path).parts):
                        continue
                    if not self.registry.is_supported(item):
                        continue
                    resolved = item.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        files.append(resolved)
            else:
                failures.append(
                    FileIngestionFailure(
                        source=str(src),
                        error=f"Unsupported path type: '{src}'",
                        error_type="DocumentLoadError",
                    )
                )

        return files, failures

    def load_file(
        self,
        path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Load a single file into Document objects."""
        try:
            return self.registry.load_file(
                path,
                metadata=metadata,
                max_file_size_bytes=self.max_file_size_bytes,
            )
        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(f"Unexpected error loading '{path}': {exc}") from exc
