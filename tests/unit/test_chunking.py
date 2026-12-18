"""Unit tests for text chunking strategies."""

from __future__ import annotations

import pytest

from easy_rag.chunking import (
    FixedSizeChunker,
    ParagraphChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    create_chunker,
)
from easy_rag.exceptions import ChunkingError
from easy_rag.models.document import Document


def test_chunk_param_validation() -> None:
    with pytest.raises(ChunkingError):
        RecursiveChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ChunkingError):
        RecursiveChunker(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ChunkingError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)


@pytest.mark.parametrize("strategy", ["recursive", "fixed", "paragraph", "sentence", "semantic"])
def test_chunking_strategies_produce_non_empty_deterministic_chunks(strategy: str) -> None:
    text = (
        "First paragraph has several sentences. It explains the background clearly.\n\n"
        "Second paragraph introduces a new topic. It also has multiple sentences for testing."
    )
    doc = Document(
        id="doc-123",
        text=text,
        metadata={"filename": "sample.txt", "page": 1},
    )
    chunker = create_chunker(strategy=strategy, chunk_size=80, chunk_overlap=10)
    chunks_a = chunker.chunk(doc)
    chunks_b = chunker.chunk(doc)

    assert len(chunks_a) >= 2
    assert all(c.text.strip() for c in chunks_a)
    assert all(c.metadata["filename"] == "sample.txt" for c in chunks_a)
    assert all(c.metadata["page"] == 1 for c in chunks_a)
    assert [c.id for c in chunks_a] == [c.id for c in chunks_b]


def test_semantic_chunker_with_embed_fn() -> None:
    def fake_embed(sentences: list[str]) -> list[list[float]]:
        # Make first two sentences orthogonal to third
        return [
            [1.0, 0.0] if "dog" in s else [0.0, 1.0]
            for s in sentences
        ]

    chunker = SemanticChunker(chunk_size=500, chunk_overlap=0, embed_fn=fake_embed, similarity_threshold=0.5)
    pieces = chunker.split_text("I have a dog. The dog is happy. Quantum physics is complex.")
    assert len(pieces) == 2
    assert "dog" in pieces[0]
    assert "Quantum physics" in pieces[1]


def test_empty_document_returns_no_chunks() -> None:
    doc = Document(id="empty", text="   \n\t  ")
    assert FixedSizeChunker(chunk_size=100, chunk_overlap=10).chunk(doc) == []
    assert ParagraphChunker(chunk_size=100, chunk_overlap=10).chunk(doc) == []
    assert SentenceChunker(chunk_size=100, chunk_overlap=10).chunk(doc) == []
