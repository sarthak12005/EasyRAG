"""Input, path, and configuration validation helpers."""

from __future__ import annotations

from pathlib import Path

from easy_rag.exceptions import ChunkingError, ConfigurationError, DocumentLoadError, EmbeddingError

DEFAULT_MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


def validate_safe_path(path: Path, base_dir: Path | None = None) -> Path:
    """Resolve a path and guard against directory traversal outside base_dir if provided."""
    resolved = path.resolve()
    if base_dir is not None:
        resolved_base = base_dir.resolve()
        try:
            resolved.relative_to(resolved_base)
        except ValueError as exc:
            raise DocumentLoadError(
                f"Path '{path}' escapes allowed base directory '{resolved_base}'."
            ) from exc
    return resolved


def validate_file_readable(
    path: Path,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> Path:
    """Verify that a path exists, is a regular file, and is within size limits."""
    if not path.exists():
        raise DocumentLoadError(f"File not found: '{path}'")
    if not path.is_file():
        raise DocumentLoadError(f"Path is not a file: '{path}'")
    size = path.stat().st_size
    if size > max_file_size_bytes:
        raise DocumentLoadError(
            f"File '{path}' ({size} bytes) exceeds max allowed size ({max_file_size_bytes} bytes)."
        )
    return path


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap values."""
    if chunk_size <= 0:
        raise ChunkingError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ChunkingError(f"chunk_overlap must be non-negative, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )


def validate_embedding_dimensions(
    vectors: list[list[float]],
    expected_dim: int | None = None,
) -> int:
    """Validate that all embedding vectors are non-empty and share the same dimension."""
    if not vectors:
        if expected_dim is not None:
            return expected_dim
        raise EmbeddingError("Cannot validate dimensions of an empty embedding batch.")

    dim = len(vectors[0])
    if dim == 0:
        raise EmbeddingError("Embedding vector has dimension 0.")

    if expected_dim is not None and dim != expected_dim:
        raise EmbeddingError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {dim}."
        )

    for idx, vec in enumerate(vectors):
        if len(vec) != dim:
            raise EmbeddingError(
                f"Inconsistent embedding dimension at index {idx}: expected {dim}, got {len(vec)}."
            )
    return dim


def require_non_empty_str(value: str | None, name: str) -> str:
    """Validate that a required string setting is present and non-empty."""
    if value is None or not value.strip():
        raise ConfigurationError(f"Missing required configuration value: '{name}'.")
    return value.strip()
