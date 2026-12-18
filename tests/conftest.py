"""Shared pytest fixtures for EasyRAG tests."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from easy_rag.embeddings.base import EmbeddingProvider


class DeterministicTestEmbedder(EmbeddingProvider):
    """Fast, deterministic, offline bag-of-words hash embedder for tests.

    Produces normalized 64-dimensional vectors where texts sharing words have
    high cosine similarity, enabling realistic semantic-search assertions
    without network access or model downloads.
    """

    def __init__(self, dim: int = 64, model_name: str = "test-hash-64") -> None:
        super().__init__(model_name=model_name, batch_size=32, cache_enabled=True)
        self._dim = dim
        self._dimension = dim

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self._dim
            sign = 1.0 if (digest[2] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


@pytest.fixture
def test_embedder() -> DeterministicTestEmbedder:
    """Return a fresh deterministic offline embedder."""
    return DeterministicTestEmbedder()


@pytest.fixture
def sample_docs_dir(tmp_path: Path) -> Path:
    """Create a temporary directory populated with PDF, DOCX, TXT, MD, HTML, CSV, and JSON files."""
    import pymupdf
    from docx import Document as WordDocument

    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()

    # 1. TXT
    (docs_dir / "faq.txt").write_text(
        "Q: How do I reset my password?\nA: Visit the account portal and click Reset Password.",
        encoding="utf-8",
    )

    # 2. Markdown
    (docs_dir / "architecture.md").write_text(
        "# System Architecture\n\nEasyRAG uses modular loaders, chunkers, and vector stores.",
        encoding="utf-8",
    )

    # 3. PDF (2 pages)
    pdf_path = docs_dir / "company_policy.pdf"
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Company Policy Overview. Remote work is allowed three days a week.")
    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Leave Policy: Employees receive 20 days of paid annual leave.")
    pdf.save(str(pdf_path))
    pdf.close()

    # 4. DOCX
    docx_path = docs_dir / "employee_handbook.docx"
    word = WordDocument()
    word.add_paragraph("Employee Handbook")
    word.add_paragraph("Expense reimbursement requests must be submitted within 30 days.")
    table = word.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Benefit"
    table.cell(0, 1).text = "Details"
    table.cell(1, 0).text = "Health Insurance"
    table.cell(1, 1).text = "Full medical and dental coverage."
    word.save(str(docx_path))

    # 5. HTML
    (docs_dir / "guide.html").write_text(
        "<html><head><title>Onboarding Guide</title><script>alert(1)</script></head>"
        "<body><h1>Welcome</h1><p>Complete security training in week one.</p></body></html>",
        encoding="utf-8",
    )

    # 6. CSV
    (docs_dir / "offices.csv").write_text(
        "city,country,timezone\nLondon,UK,GMT\nBangalore,India,IST\n",
        encoding="utf-8",
    )

    # 7. JSON
    (docs_dir / "settings.json").write_text(
        '{"support": {"email": "help@example.com", "sla_hours": 24}}',
        encoding="utf-8",
    )

    return docs_dir
