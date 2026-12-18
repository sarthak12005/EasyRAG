"""PostgreSQL + pgvector vector store adapter."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from easy_rag.exceptions import ConfigurationError, VectorStoreError
from easy_rag.models.search_result import SearchResult
from easy_rag.vectorstores.base import CollectionConfig, VectorRecord, VectorStore

# Keep collection_name <= 55 chars so "easyrag_" + name stays within PostgreSQL's 63-byte identifier limit
_VALID_IDENTIFIER = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,54}$")


class PgVectorStore(VectorStore):
    """VectorStore adapter for PostgreSQL with the ``pgvector`` extension.

    Score semantics: ``1.0 - (embedding <=> query_vector)`` (cosine similarity).
    """

    def __init__(
        self,
        collection_name: str = "default",
        connection_string: str | None = None,
    ) -> None:
        if not _VALID_IDENTIFIER.match(collection_name):
            raise ConfigurationError(
                f"Invalid pgvector collection name '{collection_name}'. "
                "Use alphanumeric characters and underscores only."
            )
        self.collection_name = collection_name
        self._table_name = f"easyrag_{collection_name}"
        self._connection_string = connection_string or os.getenv("PGVECTOR_CONNECTION_STRING")
        if not self._connection_string:
            raise ConfigurationError(
                "pgvector store requires PGVECTOR_CONNECTION_STRING to be set."
            )
        self._dimension: int | None = None

    def _connect(self) -> Any:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise ConfigurationError(
                "pgvector store requires 'psycopg[binary]' and 'pgvector'. "
                "Install with: pip install 'easy-knowledge-rag[pgvector]'"
            ) from exc

        try:
            conn = psycopg.connect(self._connection_string)
            register_vector(conn)
            return conn
        except Exception as exc:
            raise VectorStoreError(f"Failed to connect to PostgreSQL: {type(exc).__name__}") from exc

    def validate_connection(self) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
        return True

    def create_collection(self, config: CollectionConfig) -> None:
        self._dimension = config.dimension
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self._table_name} (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        text TEXT NOT NULL,
                        embedding vector({int(config.dimension)}) NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
                    )
                    """
                )
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{self._table_name}_doc_id "
                    f"ON {self._table_name} (document_id)"
                )
            conn.commit()

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        with self._connect() as conn:
            with conn.cursor() as cur:
                for rec in records:
                    cur.execute(
                        f"""
                        INSERT INTO {self._table_name} (id, document_id, text, embedding, metadata)
                        VALUES (%s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (id) DO UPDATE SET
                            document_id = EXCLUDED.document_id,
                            text = EXCLUDED.text,
                            embedding = EXCLUDED.embedding,
                            metadata = EXCLUDED.metadata
                        """,
                        (
                            rec.id,
                            rec.document_id,
                            rec.text,
                            rec.vector,
                            json.dumps(rec.metadata),
                        ),
                    )
            conn.commit()

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []
        where_clause = ""
        params: list[Any] = [vector]
        if filters:
            where_clause = "WHERE metadata @> %s::jsonb"
            params.append(json.dumps(filters))
        params.extend([vector, top_k])

        sql = (
            f"SELECT id, document_id, text, 1 - (embedding <=> %s::vector) AS score, metadata "
            f"FROM {self._table_name} {where_clause} "
            f"ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()

        results: list[SearchResult] = []
        for rec_id, doc_id, text, score, meta in rows:
            score_f = float(score)
            if score_threshold is not None and score_f < score_threshold:
                continue
            results.append(
                SearchResult(
                    chunk_id=str(rec_id),
                    document_id=str(doc_id),
                    text=str(text),
                    score=score_f,
                    metadata=dict(meta or {}),
                )
            )
        return results

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._table_name} WHERE id = ANY(%s)",
                    (ids,),
                )
                deleted = cur.rowcount
            conn.commit()
        return int(deleted or 0)

    def delete_by_document_id(self, document_id: str) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._table_name} WHERE document_id = %s",
                    (document_id,),
                )
                deleted = cur.rowcount
            conn.commit()
        return int(deleted or 0)

    def count(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self._table_name}")
            row = cur.fetchone()
        return int(row[0]) if row else 0
