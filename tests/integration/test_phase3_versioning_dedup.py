"""Integration tests for Phase 3 content deduplication and document versioning."""

from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path

from easy_rag import KnowledgeBase


def test_duplicate_policy_skip_and_allow(tmp_path: Path, test_embedder) -> None:
    file_a = tmp_path / "policy_a.txt"
    file_b = tmp_path / "policy_b.txt"
    content = "Identical content across two different file paths."
    file_a.write_text(content, encoding="utf-8")
    file_b.write_text(content, encoding="utf-8")

    # Default duplicate_policy="skip" avoids re-embedding identical content
    kb_skip = KnowledgeBase(embedder=test_embedder, duplicate_policy="skip")
    res_skip = kb_skip.add([file_a, file_b])
    assert res_skip.documents_added == 1
    assert res_skip.documents_skipped == 1
    assert kb_skip.stats()["document_count"] == 1

    # duplicate_policy="allow" indexes both files
    kb_allow = KnowledgeBase(embedder=test_embedder, duplicate_policy="allow")
    res_allow = kb_allow.add([file_a, file_b])
    assert res_allow.documents_added == 2
    assert res_allow.documents_skipped == 0
    assert kb_allow.stats()["document_count"] == 2


def test_document_versioning_and_persistence(tmp_path: Path, test_embedder) -> None:
    doc = tmp_path / "spec.txt"
    doc.write_text("Version one specification content.", encoding="utf-8")

    kb = KnowledgeBase(embedder=test_embedder)
    kb.add([doc])
    entry_v1 = next(iter(kb.manifest.documents.values()))
    assert entry_v1.version == 1
    assert entry_v1.previous_checksum is None
    assert entry_v1.updated_at is None
    checksum_v1 = entry_v1.checksum

    doc.write_text("Version two updated specification content.", encoding="utf-8")
    res = kb.add([doc])
    assert res.documents_updated == 1
    entry_v2 = next(iter(kb.manifest.documents.values()))
    assert entry_v2.version == 2
    assert entry_v2.previous_checksum == checksum_v1
    assert entry_v2.updated_at is not None

    save_path = tmp_path / "versioned.knowledge"
    kb.save(save_path)
    reloaded = KnowledgeBase.load(save_path, embedder=test_embedder)
    reloaded_entry = next(iter(reloaded.manifest.documents.values()))
    assert reloaded_entry.version == 2
    assert reloaded_entry.previous_checksum == checksum_v1
    assert reloaded_entry.updated_at is not None


def test_load_legacy_v1_knowledge_without_version_columns(tmp_path: Path, test_embedder) -> None:
    legacy_path = tmp_path / "legacy.knowledge"
    conn = sqlite3.connect(str(legacy_path))
    cur = conn.cursor()
    cur.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    cur.execute(
        """
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            filename TEXT NOT NULL,
            checksum TEXT NOT NULL,
            chunk_ids TEXT NOT NULL,
            metadata TEXT NOT NULL,
            indexed_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            metadata TEXT NOT NULL
        )
        """
    )
    cur.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?)",
        [
            ("schema_version", "1.0.0"),
            ("embedding_provider", "sentence-transformers"),
            ("embedding_model", "test-hash-64"),
            ("embedding_dimension", "64"),
            ("chunk_size", "1000"),
            ("chunk_overlap", "150"),
            ("chunking_strategy", "recursive"),
            ("collection_name", "default"),
        ],
    )
    cur.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "doc-legacy",
            "/tmp/legacy.txt",
            "legacy.txt",
            "abc123",
            json.dumps(["chunk-1"]),
            json.dumps({}),
            "2026-01-01T00:00:00+00:00",
        ),
    )
    vec = test_embedder.embed_query("legacy content")
    cur.execute(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
        (
            "chunk-1",
            "doc-legacy",
            "legacy content",
            struct.pack(f"<{len(vec)}f", *vec),
            json.dumps({"filename": "legacy.txt"}),
        ),
    )
    conn.commit()
    conn.close()

    loaded = KnowledgeBase.load(legacy_path, embedder=test_embedder)
    entry = loaded.manifest.documents["doc-legacy"]
    assert entry.version == 1
    assert entry.previous_checksum is None
    assert entry.updated_at is None
