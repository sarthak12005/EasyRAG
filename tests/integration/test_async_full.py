"""Comprehensive asyncio tests for non-blocking AsyncKnowledgeBase parity."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from easy_rag import AsyncKnowledgeBase
from easy_rag.vectorstores.local import LocalVectorStore


@pytest.mark.asyncio
async def test_async_add_texts_search_and_skip(test_embedder) -> None:
    kb = AsyncKnowledgeBase(embedder=test_embedder)
    first = await kb.add_texts(
        [
            "Async ingestion keeps FastAPI event loops responsive.",
            "Employees receive 22 days of annual paid vacation.",
        ],
        metadatas=[{"topic": "async"}, {"topic": "hr"}],
        document_ids=["doc-async", "doc-hr"],
    )
    assert first.documents_added == 2
    assert first.chunks_created == 2

    second = await kb.add_texts(
        ["Async ingestion keeps FastAPI event loops responsive."],
        document_ids=["doc-async"],
    )
    assert second.documents_skipped == 1

    hits = await kb.search("annual paid vacation", top_k=2, filters={"topic": "hr"})
    assert len(hits) == 1
    assert "22 days" in hits[0].text


@pytest.mark.asyncio
async def test_async_save_load_stats_and_health_check(
    tmp_path: Path,
    test_embedder,
) -> None:
    kb = AsyncKnowledgeBase(embedder=test_embedder)
    await kb.add_texts(["Saved asynchronously to SQLite .knowledge file."])

    stats = await kb.astats()
    assert stats["document_count"] == 1
    assert stats["chunk_count"] == 1

    health = await kb.ahealth_check()
    assert health["status"] == "healthy"
    assert health["vector_store"]["connected"] is True

    with patch.object(kb.vector_store, "validate_connection", side_effect=RuntimeError("down")):
        degraded = await kb.ahealth_check()
    assert degraded["status"] == "degraded"
    assert degraded["vector_store"]["error"] == "RuntimeError"

    kb_path = tmp_path / "async_store.knowledge"
    await kb.save(kb_path)
    assert kb_path.exists()

    reloaded = await AsyncKnowledgeBase.load(kb_path, embedder=test_embedder)
    hits = await reloaded.search("SQLite .knowledge file", top_k=1)
    assert len(hits) == 1
    assert "SQLite" in hits[0].text


@pytest.mark.asyncio
async def test_async_export_import_and_migrate(test_embedder) -> None:
    src = AsyncKnowledgeBase(embedder=test_embedder, collection_name="async_src")
    await src.add_texts(["Zero blocking vector migration with asyncio."])

    dst_store = LocalVectorStore(collection_name="async_dst")
    migrated = await src.migrate_to(dst_store, collection_name="async_dst", reembed=True)
    assert migrated == 1
    assert await dst_store.acount() == 1

    exported = await src.export_records()
    other = AsyncKnowledgeBase(embedder=test_embedder, collection_name="async_other")
    imported = await other.import_records(exported)
    assert imported == 1


@pytest.mark.asyncio
async def test_async_concurrent_add_and_search(sample_docs_dir: Path, test_embedder) -> None:
    kb = AsyncKnowledgeBase(embedder=test_embedder)
    res, _ = await asyncio.gather(
        kb.add(sample_docs_dir, max_concurrency=4),
        kb.search("anything before data", top_k=2),
    )
    assert res.documents_added == 7

    # Concurrent searches should all complete cleanly
    results = await asyncio.gather(
        kb.search("paid annual leave", top_k=2),
        kb.search("expense reimbursement", top_k=2),
        kb.search("security training", top_k=2),
    )
    assert all(len(r) >= 1 for r in results)


@pytest.mark.asyncio
async def test_async_sync_detects_deleted_files(tmp_path: Path, test_embedder) -> None:
    docs = tmp_path / "async_sync_docs"
    docs.mkdir()
    keep = docs / "keep.txt"
    drop = docs / "drop.txt"
    keep.write_text("Keep this file.", encoding="utf-8")
    drop.write_text("Drop this file.", encoding="utf-8")

    kb = AsyncKnowledgeBase(embedder=test_embedder)
    await kb.sync(docs)
    assert (await kb.astats())["document_count"] == 2

    drop.unlink()
    sync_res = await kb.sync(docs, delete_missing=True)
    assert sync_res.documents_deleted == 1
    assert (await kb.astats())["document_count"] == 1
