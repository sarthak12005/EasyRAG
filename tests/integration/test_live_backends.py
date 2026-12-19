"""Opt-in live integration tests against containerized vector databases.

Run with:
    docker compose -f docker-compose.integration.yml up -d
    pytest -m integration_live
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from easy_rag import KnowledgeBase
from easy_rag.vectorstores.qdrant import QdrantVectorStore


@pytest.mark.integration_live
def test_qdrant_live_roundtrip(tmp_path: Path, test_embedder) -> None:
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    store = QdrantVectorStore(collection_name="easyrag_live_test", url=url)
    assert store.validate_connection() is True

    doc = tmp_path / "policy.txt"
    doc.write_text("Live Qdrant integration test policy: 25 days vacation.", encoding="utf-8")

    kb = KnowledgeBase(embedder=test_embedder, vector_store_instance=store)
    res = kb.add([doc], metadata={"env": "live"})
    assert res.documents_added == 1

    hits = kb.search("vacation days", top_k=2, filters={"env": "live"})
    assert len(hits) >= 1
    assert "25 days vacation" in hits[0].text

    deleted = kb.delete("policy")
    assert deleted >= 1
