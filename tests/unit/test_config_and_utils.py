"""Unit tests for configuration, validation, and hashing utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from easy_rag.config import EasyRAGConfig
from easy_rag.exceptions import ConfigurationError, DocumentLoadError, EmbeddingError
from easy_rag.utils.hashing import compute_file_checksum, stable_chunk_id, stable_document_id
from easy_rag.utils.validation import validate_embedding_dimensions, validate_safe_path


def test_config_from_env_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("RAG_VECTOR_DB", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "https://example.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-secret")
    monkeypatch.setenv("RAG_COLLECTION", "company_docs")

    cfg = EasyRAGConfig()
    assert cfg.embedding_provider == "openai"
    assert cfg.resolved_embedding_model() == "text-embedding-3-small"
    assert cfg.vector_store == "qdrant"
    assert cfg.collection_name == "company_docs"

    safe = cfg.to_safe_dict()
    assert "sk-super-secret-value" not in str(safe)
    assert "qdrant-secret" not in str(safe)
    assert "sk-super-secret-value" not in repr(cfg)


def test_config_invalid_chunk_overlap_raises() -> None:
    from easy_rag.exceptions import ChunkingError

    with pytest.raises(ChunkingError):
        EasyRAGConfig(chunk_size=100, chunk_overlap=200)


def test_config_from_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        EasyRAGConfig.from_file(tmp_path / "missing.json")


def test_hashing_and_stable_ids(tmp_path: Path) -> None:
    f = tmp_path / "doc.txt"
    f.write_text("hello world", encoding="utf-8")
    c1 = compute_file_checksum(f)
    c2 = compute_file_checksum(f)
    assert c1 == c2
    assert len(c1) == 64

    id1 = stable_document_id(f)
    id2 = stable_document_id(f)
    assert id1 == id2

    cid1 = stable_chunk_id(id1, 0, "hello")
    cid2 = stable_chunk_id(id1, 0, "hello")
    cid3 = stable_chunk_id(id1, 0, "changed")
    assert cid1 == cid2
    assert cid1 != cid3


def test_path_traversal_guard(tmp_path: Path) -> None:
    base = tmp_path / "allowed"
    base.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(DocumentLoadError):
        validate_safe_path(outside, base_dir=base)


def test_embedding_dimension_validation() -> None:
    assert validate_embedding_dimensions([[0.1, 0.2, 0.3]]) == 3
    with pytest.raises(EmbeddingError):
        validate_embedding_dimensions([[0.1, 0.2]], expected_dim=3)
    with pytest.raises(EmbeddingError):
        validate_embedding_dimensions([[0.1, 0.2], [0.1, 0.2, 0.3]])
