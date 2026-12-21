"""Integration tests for Phase 4 hybrid search, RAGEvaluator, and monitoring."""

from __future__ import annotations

import json
from pathlib import Path

from easy_rag import (
    AsyncKnowledgeBase,
    CallbackSink,
    EvalSample,
    InMemorySink,
    JSONLSink,
    KnowledgeBase,
    RAGEvaluator,
)


def test_hybrid_keyword_and_dense_search(test_embedder) -> None:
    kb = KnowledgeBase(embedder=test_embedder)
    kb.add_texts(
        [
            "Error code ERR-4092 means the webhook signature verification failed.",
            "Employees receive 20 days of paid annual leave per calendar year.",
            "Submit travel receipts within 30 days for expense reimbursement.",
        ],
        document_ids=["doc-err", "doc-leave", "doc-exp"],
    )

    kw_hits = kb.search("ERR-4092", top_k=2, mode="keyword")
    assert len(kw_hits) == 1
    assert kw_hits[0].document_id == "doc-err"

    hybrid_hits = kb.search("ERR-4092 webhook signature", top_k=2, mode="hybrid")
    assert len(hybrid_hits) >= 1
    assert hybrid_hits[0].document_id == "doc-err"


def test_rag_evaluator_json_and_compare(tmp_path: Path, test_embedder) -> None:
    kb = KnowledgeBase(embedder=test_embedder)
    kb.add_texts(
        [
            "Paid annual leave is 24 days for full-time employees.",
            "Expense receipts must be submitted within 30 days.",
            "Password resets are handled via the SSO portal.",
        ],
        document_ids=["leave_doc", "expense_doc", "sso_doc"],
    )

    dataset_path = tmp_path / "eval.json"
    dataset_path.write_text(
        json.dumps(
            [
                {"query": "paid annual leave days", "relevant_document_ids": ["leave_doc"]},
                {"query": "expense receipts 30 days", "relevant_substrings": ["30 days"]},
            ]
        ),
        encoding="utf-8",
    )

    evaluator = RAGEvaluator(kb)
    report = evaluator.evaluate(dataset_path, k_values=(1, 3), mode="hybrid")
    assert report.sample_count == 2
    assert report.mrr == 1.0
    assert report.recall_at_k[1] == 1.0
    assert report.ndcg_at_k[3] == 1.0
    assert "Evaluation Summary" in report.summary()

    comparison = evaluator.compare(
        evaluator,
        [EvalSample(query="SSO password reset", relevant_document_ids=["sso_doc"])],
        k_values=(1, 3),
        mode="dense",
        other_mode="hybrid",
    )
    assert "deltas" in comparison
    assert "mrr" in comparison["deltas"]


def test_monitoring_sinks_record_without_leaking_content(tmp_path: Path, test_embedder) -> None:
    sink = InMemorySink()
    kb = KnowledgeBase(embedder=test_embedder, monitoring=True, telemetry_sink=sink)

    secret_text = "CONFIDENTIAL_DOC_BODY_SHOULD_NOT_BE_LOGGED"
    kb.add_texts([secret_text], document_ids=["sec-doc"])
    kb.search("confidential", top_k=1, mode="hybrid")

    assert kb.monitor is not None
    summary = kb.monitor.summary()
    assert summary["documents_indexed"] == 1
    assert summary["search_requests"] == 1
    assert summary["search_latency_p50_ms"] is not None

    serialized = json.dumps([e.model_dump(mode="json") for e in sink.events])
    assert secret_text not in serialized

    jsonl_path = tmp_path / "telemetry.jsonl"
    jsonl_sink = JSONLSink(jsonl_path)
    jsonl_sink.emit(sink.events[0])
    assert jsonl_path.exists()
    assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 1

    captured = []
    cb_sink = CallbackSink(captured.append)
    cb_sink.emit(sink.events[0])
    assert len(captured) == 1


async def test_async_hybrid_search_and_monitoring(test_embedder) -> None:
    sink = InMemorySink()
    kb = AsyncKnowledgeBase(embedder=test_embedder, monitoring=True, telemetry_sink=sink)
    await kb.add_texts(
        ["Async hybrid search handles exact ID TXN-7788 cleanly."],
        document_ids=["txn-doc"],
    )
    hits = await kb.search("TXN-7788", top_k=1, mode="hybrid")
    assert len(hits) == 1
    assert hits[0].document_id == "txn-doc"
    assert kb.monitor is not None
    assert kb.monitor.summary()["search_requests"] == 1
