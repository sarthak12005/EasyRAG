"""Integration tests for the local end-to-end KnowledgeBase pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from easy_rag import AsyncKnowledgeBase, KnowledgeBase
from easy_rag.exceptions import IndexingError, StorageError


def test_add_pdf_docx_and_search(sample_docs_dir: Path, test_embedder) -> None:
    kb = KnowledgeBase(embedder=test_embedder)
    res = kb.add(
        [
            sample_docs_dir / "company_policy.pdf",
            sample_docs_dir / "employee_handbook.docx",
            sample_docs_dir / "faq.txt",
        ]
    )
    assert res.documents_added == 3
    assert res.chunks_created >= 3
    assert not res.has_failures

    leave_hits = kb.search("What is the paid annual leave policy?", top_k=3)
    assert len(leave_hits) >= 1
    assert any("annual leave" in hit.text.lower() for hit in leave_hits)
    pdf_hit = next(h for h in leave_hits if h.metadata.get("filename") == "company_policy.pdf")
    assert pdf_hit.metadata["page"] == 2

    expense_hits = kb.search("expense reimbursement 30 days", top_k=3)
    assert any("reimbursement" in hit.text.lower() for hit in expense_hits)


def test_incremental_ingestion_skips_unchanged_and_updates_modified(
    tmp_path: Path,
    test_embedder,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    note = docs / "note.txt"
    note.write_text("Initial version talks about bananas and apples.", encoding="utf-8")

    kb = KnowledgeBase(embedder=test_embedder)
    first = kb.add(docs)
    assert first.documents_added == 1
    assert first.documents_skipped == 0

    # Re-add unchanged document -> skipped, no duplicate vectors
    second = kb.add(docs)
    assert second.documents_added == 0
    assert second.documents_skipped == 1
    count_before = kb.vector_store.count()

    # Modify document -> updated, old chunks replaced
    note.write_text("Updated version talks about rockets and satellites.", encoding="utf-8")
    third = kb.add(docs)
    assert third.documents_updated == 1
    assert third.documents_skipped == 0
    assert kb.vector_store.count() == count_before

    old_hits = kb.search("bananas apples", top_k=3)
    assert all("bananas" not in h.text.lower() for h in old_hits)
    new_hits = kb.search("rockets satellites", top_k=3)
    assert any("rockets" in h.text.lower() for h in new_hits)


def test_delete_document_by_stem_and_id(sample_docs_dir: Path, test_embedder) -> None:
    kb = KnowledgeBase(embedder=test_embedder)
    kb.add(sample_docs_dir)
    initial_docs = kb.stats()["document_count"]
    assert initial_docs == 7

    deleted_chunks = kb.delete("employee_handbook")
    assert deleted_chunks >= 1
    assert kb.stats()["document_count"] == initial_docs - 1

    hits = kb.search("expense reimbursement", top_k=5)
    assert all(h.metadata.get("filename") != "employee_handbook.docx" for h in hits)


def test_search_with_metadata_filters(tmp_path: Path, test_embedder) -> None:
    fin = tmp_path / "finance.txt"
    hr = tmp_path / "hr.txt"
    fin.write_text("Refund policy allows refunds within 14 days.", encoding="utf-8")
    hr.write_text("Refund policy for travel expenses requires receipts.", encoding="utf-8")

    kb = KnowledgeBase(embedder=test_embedder)
    kb.add([fin], metadata={"department": "finance"})
    kb.add([hr], metadata={"department": "hr"})

    results = kb.search("refund policy", top_k=5, filters={"department": "finance"})
    assert len(results) == 1
    assert results[0].metadata["department"] == "finance"
    assert "14 days" in results[0].text


def test_save_and_load_portable_knowledge_base(
    sample_docs_dir: Path,
    tmp_path: Path,
    test_embedder,
) -> None:
    kb = KnowledgeBase(embedder=test_embedder)
    kb.add(sample_docs_dir)

    save_path = tmp_path / "storage" / "company.knowledge"
    kb.save(save_path)
    assert save_path.exists()

    reloaded = KnowledgeBase.load(save_path, embedder=test_embedder)
    assert reloaded.stats()["document_count"] == kb.stats()["document_count"]
    assert reloaded.stats()["chunk_count"] == kb.stats()["chunk_count"]

    hits = reloaded.search("paid annual leave", top_k=3)
    assert any("annual leave" in h.text.lower() for h in hits)


def test_corrupted_knowledge_file_raises_storage_error(tmp_path: Path) -> None:
    bad_kb = tmp_path / "corrupt.knowledge"
    bad_kb.write_bytes(b"corrupted binary garbage")
    with pytest.raises(StorageError):
        KnowledgeBase.load(bad_kb)


def test_batch_add_reports_corrupted_files_without_failing_valid_ones(
    tmp_path: Path,
    test_embedder,
) -> None:
    good = tmp_path / "good.txt"
    good.write_text("Valid content about cloud backups.", encoding="utf-8")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a valid pdf")

    kb = KnowledgeBase(embedder=test_embedder)
    res = kb.add([good, bad])
    assert res.documents_added == 1
    assert res.has_failures
    assert len(res.failed_files) == 1
    assert "bad.pdf" in res.failed_files[0].source


def test_sync_detects_removed_files_and_protects_unavailable_dir(
    tmp_path: Path,
    test_embedder,
) -> None:
    docs = tmp_path / "sync_docs"
    docs.mkdir()
    f1 = docs / "keep.txt"
    f2 = docs / "remove.txt"
    f1.write_text("Keep this document in the index.", encoding="utf-8")
    f2.write_text("Temporary document to remove later.", encoding="utf-8")

    kb = KnowledgeBase(embedder=test_embedder)
    kb.sync(docs)
    assert kb.stats()["document_count"] == 2

    f2.unlink()
    sync_res = kb.sync(docs, delete_missing=True)
    assert sync_res.documents_deleted == 1
    assert sync_res.documents_skipped == 1
    assert kb.stats()["document_count"] == 1

    with pytest.raises(IndexingError):
        kb.sync(tmp_path / "nonexistent_dir")
    assert kb.stats()["document_count"] == 1


@pytest.mark.asyncio
async def test_async_knowledge_base_workflow(sample_docs_dir: Path, test_embedder) -> None:
    kb = AsyncKnowledgeBase(embedder=test_embedder)
    res = await kb.add(sample_docs_dir)
    assert res.documents_added == 7

    hits = await kb.search("paid annual leave", top_k=3)
    assert len(hits) >= 1
    assert any("annual leave" in h.text.lower() for h in hits)

    deleted = await kb.delete("faq")
    assert deleted >= 1
