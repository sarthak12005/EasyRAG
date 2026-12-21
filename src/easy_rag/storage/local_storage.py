"""SQLite-backed portable storage for EasyRAG (.knowledge files)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import struct
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from easy_rag.exceptions import StorageError
from easy_rag.storage.manifest import DocumentManifestEntry, KnowledgeManifest
from easy_rag.vectorstores.base import VectorRecord

SCHEMA_VERSION = "1.0.0"


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes) -> list[float]:
    if len(blob) % 4 != 0:
        raise StorageError("Corrupted vector blob length in knowledge file.")
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


class LocalKnowledgeStorage:
    """Safe, versioned, SQLite-backed storage for portable ``.knowledge`` files.

    Stores:
    - Knowledge base metadata & embedding configuration (never secrets/API keys)
    - Document manifest entries (checksums, source paths, chunk IDs)
    - Chunks, metadata JSON, and float32 packed embedding vectors
    """

    @staticmethod
    def save(
        path: str | Path,
        manifest: KnowledgeManifest,
        records: list[VectorRecord],
        *,
        create_backup: bool = True,
    ) -> Path:
        """Atomically save manifest and vector records to a portable SQLite file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        if create_backup and target.exists():
            backup_path = target.with_suffix(target.suffix + ".bak")
            shutil.copy2(target, backup_path)

        fd, tmp_name = tempfile.mkstemp(
            prefix=".easyrag_",
            suffix=".tmp",
            dir=str(target.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            # Close OS fd so sqlite3 can open cleanly on Windows
            import os

            os.close(fd)

            conn = sqlite3.connect(str(tmp_path))
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    CREATE TABLE meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE documents (
                        document_id TEXT PRIMARY KEY,
                        source_path TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        checksum TEXT NOT NULL,
                        chunk_ids TEXT NOT NULL,
                        metadata TEXT NOT NULL,
                        indexed_at TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1,
                        previous_checksum TEXT,
                        updated_at TEXT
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
                cur.execute(
                    "CREATE INDEX idx_chunks_document_id ON chunks(document_id)"
                )

                meta_rows = {
                    "schema_version": SCHEMA_VERSION,
                    "embedding_provider": manifest.embedding_provider,
                    "embedding_model": manifest.embedding_model,
                    "embedding_dimension": (
                        str(manifest.embedding_dimension)
                        if manifest.embedding_dimension is not None
                        else ""
                    ),
                    "chunk_size": str(manifest.chunk_size),
                    "chunk_overlap": str(manifest.chunk_overlap),
                    "chunking_strategy": manifest.chunking_strategy,
                    "collection_name": manifest.collection_name,
                }
                cur.executemany(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    list(meta_rows.items()),
                )

                doc_rows = [
                    (
                        entry.document_id,
                        entry.source_path,
                        entry.filename,
                        entry.checksum,
                        json.dumps(entry.chunk_ids),
                        json.dumps(entry.metadata),
                        entry.indexed_at.isoformat(),
                        entry.version,
                        entry.previous_checksum,
                        entry.updated_at.isoformat() if entry.updated_at else None,
                    )
                    for entry in manifest.documents.values()
                ]
                cur.executemany(
                    """
                    INSERT INTO documents
                    (document_id, source_path, filename, checksum, chunk_ids, metadata, indexed_at,
                     version, previous_checksum, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    doc_rows,
                )

                chunk_rows = [
                    (
                        rec.id,
                        rec.document_id,
                        rec.text,
                        _pack_vector(rec.vector),
                        json.dumps(rec.metadata),
                    )
                    for rec in records
                ]
                cur.executemany(
                    """
                    INSERT INTO chunks (id, document_id, text, vector, metadata)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )
                conn.commit()
            finally:
                conn.close()

            tmp_path.replace(target)
            return target
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise StorageError(f"Failed to save knowledge base to '{target}': {exc}") from exc

    @staticmethod
    def load(path: str | Path) -> tuple[KnowledgeManifest, list[VectorRecord]]:
        """Load manifest and vector records from a portable SQLite ``.knowledge`` file."""
        source = Path(path)
        if not source.exists():
            raise StorageError(f"Knowledge base file not found: '{source}'.")
        if not source.is_file():
            raise StorageError(f"Knowledge base path is not a file: '{source}'.")

        try:
            conn = sqlite3.connect(str(source))
        except sqlite3.Error as exc:
            raise StorageError(f"Unable to open knowledge base '{source}': {exc}") from exc

        try:
            cur = conn.cursor()
            tables = {
                row[0]
                for row in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            required_tables = {"meta", "documents", "chunks"}
            if not required_tables.issubset(tables):
                raise StorageError(
                    f"Corrupted or invalid knowledge base '{source}': missing required tables."
                )

            meta: dict[str, Any] = dict(cur.execute("SELECT key, value FROM meta").fetchall())
            version = meta.get("schema_version")
            if version != SCHEMA_VERSION:
                raise StorageError(
                    f"Unsupported knowledge base schema version '{version}' "
                    f"(expected '{SCHEMA_VERSION}')."
                )

            dim_raw = meta.get("embedding_dimension", "")
            dim = int(dim_raw) if dim_raw else None

            doc_columns = {
                row[1] for row in cur.execute("PRAGMA table_info(documents)").fetchall()
            }
            has_version_cols = {"version", "previous_checksum", "updated_at"}.issubset(doc_columns)
            docs: dict[str, DocumentManifestEntry] = {}
            if has_version_cols:
                query = (
                    "SELECT document_id, source_path, filename, checksum, chunk_ids, "
                    "metadata, indexed_at, version, previous_checksum, updated_at FROM documents"
                )
            else:
                query = (
                    "SELECT document_id, source_path, filename, checksum, chunk_ids, "
                    "metadata, indexed_at FROM documents"
                )
            for row in cur.execute(query).fetchall():
                if has_version_cols:
                    (
                        doc_id,
                        source_path,
                        filename,
                        checksum,
                        chunk_ids_json,
                        meta_json,
                        indexed_at,
                        doc_version,
                        prev_checksum,
                        updated_at_raw,
                    ) = row
                else:
                    (
                        doc_id,
                        source_path,
                        filename,
                        checksum,
                        chunk_ids_json,
                        meta_json,
                        indexed_at,
                    ) = row
                    doc_version, prev_checksum, updated_at_raw = 1, None, None
                docs[doc_id] = DocumentManifestEntry(
                    document_id=doc_id,
                    source_path=source_path,
                    filename=filename,
                    checksum=checksum,
                    chunk_ids=json.loads(chunk_ids_json),
                    metadata=json.loads(meta_json),
                    indexed_at=datetime.fromisoformat(indexed_at),
                    version=int(doc_version or 1),
                    previous_checksum=prev_checksum,
                    updated_at=datetime.fromisoformat(updated_at_raw) if updated_at_raw else None,
                )

            manifest = KnowledgeManifest(
                schema_version=version,
                embedding_provider=meta.get("embedding_provider", "sentence-transformers"),
                embedding_model=meta.get("embedding_model", "all-MiniLM-L6-v2"),
                embedding_dimension=dim,
                chunk_size=int(meta.get("chunk_size", "1000")),
                chunk_overlap=int(meta.get("chunk_overlap", "150")),
                chunking_strategy=meta.get("chunking_strategy", "recursive"),
                collection_name=meta.get("collection_name", "default"),
                documents=docs,
            )

            records: list[VectorRecord] = []
            for row in cur.execute(
                "SELECT id, document_id, text, vector, metadata FROM chunks"
            ).fetchall():
                rec_id, doc_id, text, vec_blob, rec_meta_json = row
                records.append(
                    VectorRecord(
                        id=rec_id,
                        document_id=doc_id,
                        text=text,
                        vector=_unpack_vector(vec_blob),
                        metadata=json.loads(rec_meta_json),
                    )
                )

            return manifest, records
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Corrupted knowledge base '{source}': {exc}") from exc
        finally:
            conn.close()
