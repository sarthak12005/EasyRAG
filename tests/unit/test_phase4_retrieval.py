"""Unit tests for Phase 4 BM25, RRF fusion, and reranking."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from easy_rag import BM25Index, CrossEncoderReranker, SearchResult, reciprocal_rank_fusion
from easy_rag.exceptions import ConfigurationError


def test_bm25_index_ranking_filtering_and_deletion() -> None:
    index = BM25Index()
    index.add("c1", "d1", "Invoice INV-2026-991 was paid in full.", {"dept": "finance"})
    index.add("c2", "d2", "Employee annual leave policy allows 20 days.", {"dept": "hr"})
    index.add("c3", "d3", "Invoice summary for Q3 engineering spend.", {"dept": "eng"})

    hits = index.search("INV-2026-991", top_k=3)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"

    filtered = index.search("invoice", top_k=3, filters={"dept": "eng"})
    assert len(filtered) == 1
    assert filtered[0].chunk_id == "c3"

    removed = index.remove_by_document_id("d1")
    assert removed == 1
    assert index.count() == 2
    assert index.search("INV-2026-991", top_k=3) == []


def test_reciprocal_rank_fusion_boosts_shared_hits() -> None:
    r1 = SearchResult(chunk_id="c1", document_id="d1", text="one", score=0.9, metadata={})
    r2 = SearchResult(chunk_id="c2", document_id="d2", text="two", score=0.8, metadata={})
    r3 = SearchResult(chunk_id="c3", document_id="d3", text="three", score=0.7, metadata={})

    fused = reciprocal_rank_fusion(
        dense_results=[r1, r2],
        keyword_results=[r2, r3],
        top_k=3,
    )
    assert fused[0].chunk_id == "c2"  # ranked #2 in dense and #1 in keyword -> highest RRF score
    assert {r.chunk_id for r in fused} == {"c1", "c2", "c3"}


def test_cross_encoder_reranker_with_mocked_model() -> None:
    fake_model = SimpleNamespace(predict=lambda pairs: [0.1, 0.95, 0.4])
    reranker = CrossEncoderReranker(model=fake_model)

    candidates = [
        SearchResult(chunk_id="c1", document_id="d1", text="weak", score=0.9, metadata={}),
        SearchResult(chunk_id="c2", document_id="d2", text="best", score=0.2, metadata={}),
        SearchResult(chunk_id="c3", document_id="d3", text="mid", score=0.5, metadata={}),
    ]
    ranked = reranker.rerank("query", candidates, top_k=2)
    assert [r.chunk_id for r in ranked] == ["c2", "c3"]
    assert ranked[0].score == 0.95


def test_cross_encoder_missing_dep_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    reranker = CrossEncoderReranker()
    candidates = [
        SearchResult(chunk_id="c1", document_id="d1", text="text", score=0.5, metadata={})
    ]
    with pytest.raises(ConfigurationError):
        reranker.rerank("query", candidates, top_k=1)
