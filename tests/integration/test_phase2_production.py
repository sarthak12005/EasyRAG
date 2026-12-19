"""Phase 2 tests for health checks, provider migration, and Retry-After handling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from easy_rag import KnowledgeBase
from easy_rag.embeddings.base import EmbeddingProvider
from easy_rag.vectorstores.local import LocalVectorStore


def test_health_check_healthy_and_degraded(tmp_path: Path, test_embedder) -> None:
    doc = tmp_path / "note.txt"
    doc.write_text("Health check test content.", encoding="utf-8")

    kb = KnowledgeBase(embedder=test_embedder)
    kb.add([doc])
    health = kb.health_check()
    assert health["status"] == "healthy"
    assert health["vector_store"]["connected"] is True
    assert health["vector_store"]["chunk_count"] >= 1
    assert health["embedding"]["dimension"] == 64

    with patch.object(kb.vector_store, "validate_connection", side_effect=RuntimeError("boom")):
        degraded = kb.health_check()
    assert degraded["status"] == "degraded"
    assert degraded["vector_store"]["connected"] is False
    assert degraded["vector_store"]["error"] == "RuntimeError"


def test_export_import_and_migrate_to_target_store(tmp_path: Path, test_embedder) -> None:
    doc = tmp_path / "policy.txt"
    doc.write_text("Migration policy: Zero downtime vector migration.", encoding="utf-8")

    source_kb = KnowledgeBase(embedder=test_embedder, collection_name="src_col")
    source_kb.add([doc], metadata={"team": "platform"})

    target_store = LocalVectorStore(collection_name="dst_col")
    migrated = source_kb.migrate_to(target_store, collection_name="dst_col")
    assert migrated == source_kb.vector_store.count()
    assert target_store.count() == migrated

    exported = source_kb.export_records()
    other_kb = KnowledgeBase(embedder=test_embedder, collection_name="other_col")
    imported = other_kb.import_records(exported)
    assert imported == migrated
    hits = other_kb.search("zero downtime migration", top_k=1)
    assert len(hits) == 1
    assert hits[0].metadata["team"] == "platform"


class _FlakyRetryEmbedder(EmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(model_name="flaky", max_retries=2, retry_base_delay=0.01)
        self.calls = 0

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == 1:
            exc = RuntimeError("429 Too Many Requests")
            exc.response = SimpleNamespace(headers={"Retry-After": "0.25"})  # type: ignore[attr-defined]
            raise exc
        return [[1.0, 0.0] for _ in texts]


def test_embed_with_retry_respects_retry_after_header() -> None:
    embedder = _FlakyRetryEmbedder()
    with patch("easy_rag.embeddings.base.time.sleep") as mock_sleep:
        vecs = embedder.embed_documents(["hello"])
    assert vecs == [[1.0, 0.0]]
    assert embedder.calls == 2
    mock_sleep.assert_called_once_with(0.25)
